"""Standalone cross-fraction analysis, statistical testing, and visualization suite.

Reads downloaded/local evaluation artifacts across data fractions (25%, 50%, 75%, 100%)
and backbone initialization modes (``baseline``, ``ssl``, ``supervised``), verifies split
manifest consistency and image-ID alignment, runs paired bootstrap significance tests
(including direct ratio-estimator bootstrap on official RSNA mAP@[0.40:0.75] and
intra-mode scaling gains), and exports publication-grade 300-DPI figures plus thesis-ready
CSV/Markdown/JSON tables.

Pure stdlib + numpy + scipy + matplotlib (no PyTorch or GPU required).

Automatic checkpoint detection:
  Any fraction whose evaluated checkpoint is not ``checkpoint_best_rsna.pth`` (e.g., an
  interim ``frac50`` evaluated on ``checkpoint_best_total.pth``) is automatically tagged
  with ``*``, drawn with hollow markers, and annotated with a dynamic footnote. Once that
  fraction is replaced with a retrained run using ``checkpoint_best_rsna.pth``, simply
  re-running this script removes the asterisk and updates every table and figure cleanly.

Usage:
  python -m new_train.cross_fraction_analysis
  python -m new_train.cross_fraction_analysis --input-root outputs/new_train --output-dir outputs/new_train/cross_fraction
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


MODE_ORDER: tuple[str, ...] = ("baseline", "ssl", "supervised")
PAIRWISE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("ssl_vs_baseline", "ssl", "baseline"),
    ("supervised_vs_baseline", "supervised", "baseline"),
    ("ssl_vs_supervised", "ssl", "supervised"),
)
DEFAULT_FRACTIONS: tuple[int, ...] = (25, 50, 75, 100)
RSNA_IOUS: tuple[str, ...] = ("0.40", "0.45", "0.50", "0.55", "0.60", "0.65", "0.70", "0.75")

MODE_STYLE: dict[str, dict[str, str]] = {
    "baseline": {
        "label": "Baseline (Original RF-DETR)",
        "short": "Baseline",
        "color": "#F59E0B",
        "text_color": "#B45309",
        "marker": "o",
        "linestyle": "-",
    },
    "ssl": {
        "label": "Continual SSL (CXR P16)",
        "short": "SSL (CXR)",
        "color": "#2563EB",
        "text_color": "#1D4ED8",
        "marker": "s",
        "linestyle": "-",
    },
    "supervised": {
        "label": "Supervised (ImageNet ViT-S/16)",
        "short": "Supervised",
        "color": "#9333EA",
        "text_color": "#7E22CE",
        "marker": "^",
        "linestyle": "-",
    },
}


# ---------------------------------------------------------------------------
# Helpers: I/O, formatting, matplotlib configuration
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_checkpoint_dir(frac_dir: Path, frac: int, mode: str) -> Path | None:
    candidates = [
        frac_dir / "checkpoints" / mode,
        frac_dir / "checkpoints" / "new_train" / f"rfdetr-new-frac{frac}-{mode}-s42",
        frac_dir / "checkpoints" / f"rfdetr-new-frac{frac}-{mode}-s42",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return None


def _resolve_eval_json(frac_dir: Path, frac: int, mode: str, split: str) -> Path | None:
    candidates = [
        frac_dir / "eval" / f"rsna_{mode}_{split}.json",
        frac_dir / "eval_new" / f"frac{frac}" / f"rsna_{mode}_{split}.json",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _parse_metrics_csv(path: Path | None) -> dict[str, Any]:
    """Parse Lightning metrics.csv into per-epoch EMA validation series and peaks."""
    if path is None or not path.is_file():
        return {
            "epochs": [],
            "val_rsna_official": [],
            "val_rsna_pos": [],
            "val_rsna_f1_50": [],
            "val_rsna_neg_fp": [],
            "val_coco_map_50_95": [],
            "val_coco_map_50": [],
            "val_loss": [],
            "train_loss": [],
            "last_epoch": None,
            "peak_rsna_epoch": None,
            "peak_rsna_ema": None,
            "peak_coco_epoch": None,
            "peak_coco_ema": None,
            "epoch_lag": None,
        }

    by_epoch: dict[int, dict[str, float]] = {}
    col_map = {
        "val/rsna_mAP_official": "val_rsna_official",
        "val/rsna_mAP_pos": "val_rsna_pos",
        "val/rsna_f1_50": "val_rsna_f1_50",
        "val/rsna_neg_fp_rate": "val_rsna_neg_fp",
        "val/ema_mAP_50_95": "val_coco_map_50_95",
        "val/ema_mAP_50": "val_coco_map_50",
        "val/loss": "val_loss",
        "train/loss": "train_loss",
    }

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ep_raw = (row.get("epoch") or "").strip()
            if not ep_raw:
                continue
            try:
                ep = int(float(ep_raw))
            except ValueError:
                continue
            bucket = by_epoch.setdefault(ep, {})
            for src_col, dst_key in col_map.items():
                val_raw = (row.get(src_col) or "").strip()
                if val_raw != "":
                    try:
                        val = float(val_raw)
                        if math.isfinite(val):
                            bucket[dst_key] = val
                    except ValueError:
                        pass
            # Fallback if val/ema_mAP_50_95 absent on a row
            if "val_coco_map_50_95" not in bucket:
                fb = (row.get("val/mAP_50_95") or "").strip()
                if fb != "":
                    try:
                        val = float(fb)
                        if math.isfinite(val):
                            bucket["val_coco_map_50_95"] = val
                    except ValueError:
                        pass

    epochs_sorted = sorted(k for k, v in by_epoch.items() if "val_rsna_official" in v or "val_coco_map_50_95" in v)

    def _series(key: str) -> list[float | None]:
        return [by_epoch[e].get(key) for e in epochs_sorted]

    rsna_pairs = [(e, by_epoch[e]["val_rsna_official"]) for e in epochs_sorted if "val_rsna_official" in by_epoch[e]]
    coco_pairs = [(e, by_epoch[e]["val_coco_map_50_95"]) for e in epochs_sorted if "val_coco_map_50_95" in by_epoch[e]]

    peak_rsna_ep, peak_rsna_val = max(rsna_pairs, key=lambda t: t[1]) if rsna_pairs else (None, None)
    peak_coco_ep, peak_coco_val = max(coco_pairs, key=lambda t: t[1]) if coco_pairs else (None, None)
    epoch_lag = (peak_rsna_ep - peak_coco_ep) if (peak_rsna_ep is not None and peak_coco_ep is not None) else None

    return {
        "epochs": epochs_sorted,
        "val_rsna_official": _series("val_rsna_official"),
        "val_rsna_pos": _series("val_rsna_pos"),
        "val_rsna_f1_50": _series("val_rsna_f1_50"),
        "val_rsna_neg_fp": _series("val_rsna_neg_fp"),
        "val_coco_map_50_95": _series("val_coco_map_50_95"),
        "val_coco_map_50": _series("val_coco_map_50"),
        "val_loss": _series("val_loss"),
        "train_loss": _series("train_loss"),
        "last_epoch": max(by_epoch.keys()) if by_epoch else None,
        "peak_rsna_epoch": peak_rsna_ep,
        "peak_rsna_ema": peak_rsna_val,
        "peak_coco_epoch": peak_coco_ep,
        "peak_coco_ema": peak_coco_val,
        "epoch_lag": epoch_lag,
    }


def _sig_stars(p: float | None) -> str:
    if p is None or not math.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def _fmt_p(p: float | None, min_floor: float | None = None) -> str:
    if p is None or not math.isfinite(p):
        return "n/a"
    if min_floor is not None and p <= min_floor:
        return f"<{min_floor:.4f}"
    if p < 0.0001:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def _write_md_table(path: Path, title: str, headers: list[str], rows: list[list[str]], footer: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    lines.append("| " + " | ".join(headers) + " |")
    aligns = ["---" if i < 2 else "---:" for i in range(len(headers))]
    lines.append("| " + " | ".join(aligns) + " |")
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    if footer:
        lines.extend(["", footer])
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.framealpha": 0.94,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
        }
    )
    return plt


def _decollide_y_positions(
    raw_ys: list[float],
    y_min: float,
    y_max: float,
    min_sep_frac: float = 0.085,
    pad_frac: float = 0.04,
) -> list[float]:
    """Return vertically nudged y-coordinates for labels at the same x-position."""
    n = len(raw_ys)
    if n <= 1:
        return list(raw_ys)
    span = max(y_max - y_min, 1e-9)
    min_sep = min_sep_frac * span
    lo_bound = y_min + pad_frac * span
    hi_bound = y_max - pad_frac * span

    order = sorted(range(n), key=lambda i: raw_ys[i])
    pos = [raw_ys[i] for i in order]

    # Iterative bidirectional repulsion to preserve centering around original values
    for _ in range(30):
        moved = False
        for k in range(n - 1):
            gap = pos[k + 1] - pos[k]
            if gap < min_sep:
                push = 0.5 * (min_sep - gap)
                pos[k] -= push
                pos[k + 1] += push
                moved = True
        if pos[0] < lo_bound:
            shift = lo_bound - pos[0]
            pos = [p + shift for p in pos]
        if pos[-1] > hi_bound:
            shift = pos[-1] - hi_bound
            pos = [p - shift for p in pos]
        if not moved:
            break

    out = [0.0] * n
    for idx, p in zip(order, pos):
        out[idx] = p
    return out


# ---------------------------------------------------------------------------
# Data loading & integrity verification
# ---------------------------------------------------------------------------

def load_all_experiments(input_root: Path, fractions: tuple[int, ...]) -> dict[str, Any]:
    data: dict[str, Any] = {
        "input_root": str(input_root),
        "fractions": [],
        "manifests": {},
        "runs": {},  # runs[frac][mode]
        "evals": {"valid": {}, "test": {}},  # evals[split][frac][mode]
        "per_image_arrays": {"valid": {}, "test": {}},
        "eval_check_regular": {},
        "non_rsna_ckpt_fractions": [],
        "hyperparam_notes": [],
        "image_ids": {},
    }

    for frac in fractions:
        frac_dir = input_root / f"frac{frac}"
        if not frac_dir.is_dir():
            raise FileNotFoundError(f"Missing fraction directory: {frac_dir}")
        data["fractions"].append(frac)

        manifest_path = frac_dir / "rsna_split_manifest.csv"
        data["manifests"][frac] = _sha256_file(manifest_path)

        data["runs"][frac] = {}
        data["evals"]["valid"][frac] = {}
        data["evals"]["test"][frac] = {}
        data["per_image_arrays"]["valid"][frac] = {}
        data["per_image_arrays"]["test"][frac] = {}

        for mode in MODE_ORDER:
            ckpt_dir = _resolve_checkpoint_dir(frac_dir, frac, mode)
            if ckpt_dir is None:
                raise FileNotFoundError(f"Missing checkpoint metadata dir for frac{frac}/{mode}")
            run_cfg = _load_json(ckpt_dir / "run_config.json") or {}
            run_status = _load_json(ckpt_dir / "run_status.json") or {}
            history = _parse_metrics_csv(ckpt_dir / "metrics.csv")

            tk = run_cfg.get("train_kwargs") or {}
            train_split = run_cfg.get("train_split") or {}

            data["runs"][frac][mode] = {
                "ckpt_dir": str(ckpt_dir),
                "git_commit": (run_cfg.get("git_commit") or "")[:8],
                "git_commit_full": run_cfg.get("git_commit") or "",
                "manifest_sha256_cfg": run_cfg.get("split_manifest_sha256") or "",
                "balanced": bool(run_cfg.get("balanced", False)),
                "train_images": int(train_split.get("images", 0)),
                "train_pos": int(train_split.get("positive_images", 0)),
                "train_neg": int(train_split.get("negative_images", 0)),
                "train_boxes": int(train_split.get("boxes", 0)),
                "effective_batch_size": run_cfg.get("effective_batch_size"),
                "lr": tk.get("lr"),
                "lr_encoder": tk.get("lr_encoder"),
                "patience": tk.get("early_stopping_patience"),
                "min_delta": tk.get("early_stopping_min_delta"),
                "seed": tk.get("seed"),
                "completed_epochs": run_status.get("completed_epochs"),
                "elapsed_minutes": run_status.get("elapsed_minutes"),
                "status": run_status.get("status"),
                "wandb_run_id": run_status.get("wandb_run_id"),
                "history": history,
            }

            for split in ("valid", "test"):
                ev_path = _resolve_eval_json(frac_dir, frac, mode, split)
                if ev_path is None:
                    raise FileNotFoundError(f"Missing eval JSON for frac{frac}/{mode}/{split}")
                ev = _load_json(ev_path)
                assert ev is not None
                ckpt_name = Path(ev.get("checkpoint", "")).name
                per_img = ev.get("per_image") or {}
                sorted_ids = sorted(per_img.keys(), key=lambda s: int(s) if s.isdigit() else s)

                if split not in data["image_ids"]:
                    data["image_ids"][split] = sorted_ids
                    data[f"has_gt_{split}"] = np.array([bool(per_img[i]["has_gt"]) for i in sorted_ids], dtype=bool)
                else:
                    if sorted_ids != data["image_ids"][split]:
                        raise ValueError(f"Image ID mismatch in frac{frac}/{mode}/{split}!")
                    gt_cur = np.array([bool(per_img[i]["has_gt"]) for i in sorted_ids], dtype=bool)
                    if not np.array_equal(gt_cur, data[f"has_gt_{split}"]):
                        raise ValueError(f"Ground-truth flag mismatch in frac{frac}/{mode}/{split}!")

                vals_off = np.array(
                    [0.0 if per_img[i]["rsna_score"] is None else float(per_img[i]["rsna_score"]) for i in sorted_ids],
                    dtype=np.float64,
                )
                mask_off = np.array(
                    [0.0 if per_img[i]["rsna_score"] is None else 1.0 for i in sorted_ids],
                    dtype=np.float64,
                )
                detected_ok = np.array([bool(per_img[i]["detected_correctly"]) for i in sorted_ids], dtype=bool)
                gt_mask = data[f"has_gt_{split}"]
                vals_pos = vals_off[gt_mask]

                # Mathematical integrity verification against summary dict
                recomputed_off = float(vals_off.sum() / mask_off.sum())
                summary_off = float(ev["summary"]["rsna_score_official"])
                if abs(recomputed_off - summary_off) > 1e-8:
                    raise ValueError(
                        f"RSNA official mismatch in frac{frac}/{mode}/{split}: "
                        f"recomputed={recomputed_off:.10f} vs summary={summary_off:.10f}"
                    )
                recomputed_pos = float(vals_pos.mean())
                summary_pos = float(ev["summary"]["rsna_score_pos"])
                if abs(recomputed_pos - summary_pos) > 1e-8:
                    raise ValueError(
                        f"RSNA pos-only mismatch in frac{frac}/{mode}/{split}: "
                        f"recomputed={recomputed_pos:.10f} vs summary={summary_pos:.10f}"
                    )

                data["per_image_arrays"][split][frac][mode] = {
                    "vals_off": vals_off,
                    "mask_off": mask_off,
                    "vals_pos": vals_pos,
                    "detected_ok": detected_ok,
                }
                data["evals"][split][frac][mode] = {
                    "path": str(ev_path),
                    "checkpoint_name": ckpt_name,
                    "checkpoint_full": ev.get("checkpoint", ""),
                    "threshold_source": ev.get("threshold_source", ""),
                    "inference_seconds": ev.get("inference_seconds"),
                    "inference_fps": ev.get("inference_fps"),
                    "summary": ev["summary"],
                    "coco": ev["coco"],
                    "threshold_sweep": ev.get("threshold_sweep"),
                }

        # Optional interim regular checkpoint check (e.g., frac50/eval_check_regular)
        reg_dir = frac_dir / "eval_check_regular"
        if reg_dir.is_dir():
            reg_modes = {}
            for mode in MODE_ORDER:
                rp = reg_dir / f"rsna_{mode}_valid.json"
                if rp.is_file():
                    rev = _load_json(rp)
                    if rev:
                        reg_modes[mode] = {
                            "checkpoint_name": Path(rev.get("checkpoint", "")).name,
                            "rsna_score_official": rev["summary"]["rsna_score_official"],
                            "rsna_score_pos": rev["summary"]["rsna_score_pos"],
                            "coco_map_50_95": rev["coco"]["map_50_95"],
                            "conf_threshold": rev["summary"]["conf_threshold"],
                        }
            if reg_modes:
                data["eval_check_regular"][frac] = reg_modes

    # Verify manifest consistency across all fractions
    unique_manifests = {v for v in data["manifests"].values() if v is not None}
    if len(unique_manifests) != 1:
        raise ValueError(f"Split manifest SHA-256 differs across fractions: {data['manifests']}")
    data["manifest_sha256"] = next(iter(unique_manifests))

    # Automatically detect non-best_rsna fractions & early-stopping differences
    for frac in data["fractions"]:
        ckpts = {data["evals"]["test"][frac][m]["checkpoint_name"] for m in MODE_ORDER}
        pats = {data["runs"][frac][m]["patience"] for m in MODE_ORDER}
        mds = {data["runs"][frac][m]["min_delta"] for m in MODE_ORDER}
        if ckpts != {"checkpoint_best_rsna.pth"}:
            data["non_rsna_ckpt_fractions"].append(frac)
            ckpt_str = ", ".join(sorted(ckpts))
            pat_str = ", ".join(str(x) for x in sorted(pats))
            md_str = ", ".join(str(x) for x in sorted(mds))
            data["hyperparam_notes"].append(
                f"Fraction {frac}% evaluated on {ckpt_str} (best COCO EMA; early stopping patience={pat_str}, min_delta={md_str})."
            )

    return data


def _frac_tick_label(data: dict[str, Any], frac: int, include_n: bool = True) -> str:
    star = "*" if frac in data["non_rsna_ckpt_fractions"] else ""
    if not include_n:
        return f"{frac}%{star}"
    n_img = data["runs"][frac]["baseline"]["train_images"]
    return f"{frac}%{star}\n({n_img:,})"


def _footnote_text(data: dict[str, Any], extra: str = "", show_hollow_note: bool = False) -> str:
    parts: list[str] = []
    if data["hyperparam_notes"]:
        note = "*" + " ".join(data["hyperparam_notes"])
        if show_hollow_note:
            note += " Hollow markers denote checkpoint_best_total.pth."
        parts.append(note)
    if extra:
        parts.append(extra)
    return "  |  ".join(parts)


# ---------------------------------------------------------------------------
# Paired statistical testing (vectorized 10,000-resample paired bootstrap)
# ---------------------------------------------------------------------------

def paired_bootstrap_official(
    vals_a: np.ndarray,
    mask_a: np.ndarray,
    vals_b: np.ndarray,
    mask_b: np.ndarray,
    n_bootstrap: int = 10000,
    seed: int = 42,
    chunk_size: int = 2000,
) -> dict[str, Any]:
    """Paired ratio-estimator bootstrap for official RSNA mAP@[0.40:0.75] difference (A - B)."""
    n = len(vals_a)
    obs_a = float(vals_a.sum() / mask_a.sum())
    obs_b = float(vals_b.sum() / mask_b.sum())
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    pos = 0
    while pos < n_bootstrap:
        bs = min(chunk_size, n_bootstrap - pos)
        # Multinomial weights avoid materializing large (bs, n) index gathers of floats
        idx = rng.integers(0, n, size=(bs, n), dtype=np.int32)
        sa = vals_a[idx].sum(axis=1) / np.maximum(mask_a[idx].sum(axis=1), 1.0)
        sb = vals_b[idx].sum(axis=1) / np.maximum(mask_b[idx].sum(axis=1), 1.0)
        diffs[pos : pos + bs] = sa - sb
        pos += bs

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    prob_a_gt_b = float(np.mean(diffs > 0.0))
    cnt_le = int(np.sum(diffs <= 0.0))
    cnt_ge = int(np.sum(diffs >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min((cnt_le + 1) / (n_bootstrap + 1), (cnt_ge + 1) / (n_bootstrap + 1))))

    return {
        "mean_a": obs_a,
        "mean_b": obs_b,
        "observed_diff": obs_diff,
        "ci_lower": float(ci_lo),
        "ci_upper": float(ci_hi),
        "p_value_bootstrap": p_two_sided,
        "prob_a_gt_b": prob_a_gt_b,
        "significant_005": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "n_bootstrap": n_bootstrap,
        "n_images": n,
    }


def paired_bootstrap_mean(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_bootstrap: int = 10000,
    seed: int = 42,
    chunk_size: int = 2500,
) -> dict[str, Any]:
    """Paired bootstrap CI for mean difference (A - B) on positive images."""
    diff_vec = vals_a - vals_b
    n = len(diff_vec)
    obs_diff = float(diff_vec.mean())
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    pos = 0
    while pos < n_bootstrap:
        bs = min(chunk_size, n_bootstrap - pos)
        idx = rng.integers(0, n, size=(bs, n), dtype=np.int32)
        diffs[pos : pos + bs] = diff_vec[idx].mean(axis=1)
        pos += bs

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    cnt_le = int(np.sum(diffs <= 0.0))
    cnt_ge = int(np.sum(diffs >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min((cnt_le + 1) / (n_bootstrap + 1), (cnt_ge + 1) / (n_bootstrap + 1))))
    return {
        "mean_a": float(vals_a.mean()),
        "mean_b": float(vals_b.mean()),
        "observed_diff": obs_diff,
        "ci_lower": float(ci_lo),
        "ci_upper": float(ci_hi),
        "p_value_bootstrap": p_two_sided,
        "prob_a_gt_b": float(np.mean(diffs > 0.0)),
        "significant_005": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "n_bootstrap": n_bootstrap,
        "n_pairs": n,
    }


def mcnemar_continuity(ok_a: np.ndarray, ok_b: np.ndarray) -> dict[str, Any]:
    both_right = int(np.sum(ok_a & ok_b))
    both_wrong = int(np.sum((~ok_a) & (~ok_b)))
    a_right_b_wrong = int(np.sum(ok_a & (~ok_b)))
    a_wrong_b_right = int(np.sum((~ok_a) & ok_b))
    disc = a_right_b_wrong + a_wrong_b_right
    if disc == 0:
        stat, p_val = 0.0, 1.0
    else:
        stat = float((max(abs(a_right_b_wrong - a_wrong_b_right) - 1.0, 0.0) ** 2) / disc)
        p_val = float(stats.chi2.sf(stat, df=1))
    return {
        "statistic": stat,
        "p_value": p_val,
        "significant_005": bool(p_val < 0.05),
        "both_right": both_right,
        "both_wrong": both_wrong,
        "a_right_b_wrong": a_right_b_wrong,
        "a_wrong_b_right": a_wrong_b_right,
        "n_images": int(len(ok_a)),
    }


def compute_all_stats(data: dict[str, Any], n_bootstrap: int = 10000, seed: int = 42) -> dict[str, Any]:
    pairwise: dict[str, dict[int, dict[str, Any]]] = {"valid": {}, "test": {}}
    for split in ("valid", "test"):
        for frac in data["fractions"]:
            pairwise[split][frac] = {}
            for key, mode_a, mode_b in PAIRWISE_SPECS:
                arr_a = data["per_image_arrays"][split][frac][mode_a]
                arr_b = data["per_image_arrays"][split][frac][mode_b]

                boot_off = paired_bootstrap_official(
                    arr_a["vals_off"], arr_a["mask_off"],
                    arr_b["vals_off"], arr_b["mask_off"],
                    n_bootstrap=n_bootstrap, seed=seed,
                )
                boot_pos = paired_bootstrap_mean(
                    arr_a["vals_pos"], arr_b["vals_pos"],
                    n_bootstrap=n_bootstrap, seed=seed + 1,
                )
                nz = int(np.sum(arr_a["vals_pos"] != arr_b["vals_pos"]))
                if nz > 0:
                    w_res = stats.wilcoxon(arr_a["vals_pos"], arr_b["vals_pos"], zero_method="wilcox")
                    w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
                else:
                    w_stat, w_p = 0.0, 1.0
                mc = mcnemar_continuity(arr_a["detected_ok"], arr_b["detected_ok"])

                pairwise[split][frac][key] = {
                    "mode_a": mode_a,
                    "mode_b": mode_b,
                    "official_bootstrap": boot_off,
                    "positive_bootstrap": boot_pos,
                    "positive_wilcoxon": {
                        "statistic": w_stat,
                        "p_value": w_p,
                        "significant_005": bool(w_p < 0.05),
                        "n_nonzero_diffs": nz,
                    },
                    "all_images_mcnemar": mc,
                }

    # Intra-mode paired scaling comparisons across fractions (e.g., 100 vs 25)
    fracs = data["fractions"]
    scale_pairs = []
    for fa, fb in [(50, 25), (75, 25), (100, 25), (100, 50), (100, 75)]:
        if fa in fracs and fb in fracs:
            scale_pairs.append((fa, fb))

    scaling: dict[str, dict[str, dict[str, Any]]] = {"valid": {}, "test": {}}
    for split in ("valid", "test"):
        for mode in MODE_ORDER:
            scaling[split][mode] = {}
            for fa, fb in scale_pairs:
                label = f"frac{fa}_vs_frac{fb}"
                arr_a = data["per_image_arrays"][split][fa][mode]
                arr_b = data["per_image_arrays"][split][fb][mode]
                boot_off = paired_bootstrap_official(
                    arr_a["vals_off"], arr_a["mask_off"],
                    arr_b["vals_off"], arr_b["mask_off"],
                    n_bootstrap=n_bootstrap, seed=seed + 10,
                )
                boot_pos = paired_bootstrap_mean(
                    arr_a["vals_pos"], arr_b["vals_pos"],
                    n_bootstrap=n_bootstrap, seed=seed + 11,
                )
                nz = int(np.sum(arr_a["vals_pos"] != arr_b["vals_pos"]))
                w_p = float(stats.wilcoxon(arr_a["vals_pos"], arr_b["vals_pos"], zero_method="wilcox").pvalue) if nz > 0 else 1.0
                coco_a = float(data["evals"][split][fa][mode]["coco"]["map_50_95"])
                coco_b = float(data["evals"][split][fb][mode]["coco"]["map_50_95"])
                scaling[split][mode][label] = {
                    "frac_a": fa,
                    "frac_b": fb,
                    "official_bootstrap": boot_off,
                    "positive_bootstrap": boot_pos,
                    "positive_wilcoxon_p": w_p,
                    "delta_coco_map_50_95": coco_a - coco_b,
                }

    return {"pairwise": pairwise, "scaling": scaling}


# ---------------------------------------------------------------------------
# Table exporters (CSV & Markdown)
# ---------------------------------------------------------------------------

def export_tables(data: dict[str, Any], stat_res: dict[str, Any], tables_dir: Path) -> list[Path]:
    saved: list[Path] = []
    fracs = data["fractions"]
    max_frac = max(fracs)
    foot_note = _footnote_text(data)

    # 1. Master metrics tables (valid & test)
    for split in ("test", "valid"):
        base_100_off = float(data["evals"][split][max_frac]["baseline"]["summary"]["rsna_score_official"])
        csv_rows: list[dict[str, Any]] = []
        md_rows: list[list[str]] = []

        for frac in fracs:
            base_off = float(data["evals"][split][frac]["baseline"]["summary"]["rsna_score_official"])
            base_pos = float(data["evals"][split][frac]["baseline"]["summary"]["rsna_score_pos"])
            star = "*" if frac in data["non_rsna_ckpt_fractions"] else ""
            for mode in MODE_ORDER:
                ev = data["evals"][split][frac][mode]
                s = ev["summary"]
                c = ev["coco"]
                r = data["runs"][frac][mode]
                rsna_off = float(s["rsna_score_official"])
                rsna_pos = float(s["rsna_score_pos"])
                d_off = rsna_off - base_off
                d_pos = rsna_pos - base_pos
                pct_base100 = 100.0 * rsna_off / base_100_off if base_100_off > 0 else 0.0

                if mode == "baseline":
                    sig_off_str, sig_pos_str = "ref", "ref"
                else:
                    comp = stat_res["pairwise"][split][frac][f"{mode}_vs_baseline"]
                    sig_off_str = _sig_stars(comp["official_bootstrap"]["p_value_bootstrap"])
                    sig_pos_str = _sig_stars(comp["positive_wilcoxon"]["p_value"])

                csv_rows.append(
                    {
                        "fraction_pct": frac,
                        "fraction_note": "best_total" if star else "best_rsna",
                        "train_images": r["train_images"],
                        "mode": mode,
                        "checkpoint": ev["checkpoint_name"],
                        "conf_threshold": f"{s['conf_threshold']:.2f}",
                        "rsna_official": f"{rsna_off:.6f}",
                        "delta_rsna_official_vs_baseline": f"{d_off:+.6f}",
                        "sig_official_boot": sig_off_str,
                        "pct_of_baseline_100": f"{pct_base100:.2f}",
                        "rsna_pos_only": f"{rsna_pos:.6f}",
                        "delta_rsna_pos_vs_baseline": f"{d_pos:+.6f}",
                        "sig_pos_wilcoxon": sig_pos_str,
                        "rsna_legacy_tn1": f"{s['rsna_score_all_tn1']:.6f}",
                        "coco_map_50_95": f"{c['map_50_95']:.6f}",
                        "coco_map_50": f"{c['map_50']:.6f}",
                        "coco_map_75": f"{c['map_75']:.6f}",
                        "coco_mar_100": f"{c['mar_100']:.6f}",
                        "coco_mar_500": f"{c['mar_500']:.6f}",
                        "f1_50": f"{s['f1_50']:.6f}",
                        "precision_50": f"{s['precision_50']:.6f}",
                        "recall_50": f"{s['recall_50']:.6f}",
                        "image_sensitivity": f"{s['image_sensitivity']:.6f}",
                        "specificity": f"{s['specificity']:.6f}",
                        "neg_fp_rate": f"{s['neg_fp_rate']:.6f}",
                        "pos_matched_imgs": s["num_pos_matched_images"],
                        "pos_missed_imgs": s["num_pos_missed_images"],
                        "neg_tn_imgs": s["num_neg_tn_images"],
                        "neg_fp_imgs": s["num_neg_fp_images"],
                        "tp_50": s["tp_50"],
                        "fp_50": s["fp_50"],
                        "fn_50": s["fn_50"],
                    }
                )
                d_off_md = "ref" if mode == "baseline" else f"{d_off:+.4f} ({sig_off_str})"
                md_rows.append(
                    [
                        f"{frac}%{star} ({r['train_images']:,})",
                        f"`{mode}`",
                        f"{s['conf_threshold']:.2f}",
                        f"{rsna_off:.4f}",
                        d_off_md,
                        f"{pct_base100:.1f}%",
                        f"{rsna_pos:.4f}",
                        f"{s['rsna_score_all_tn1']:.4f}",
                        f"{c['map_50_95']:.4f}",
                        f"{c['map_50']:.4f}",
                        f"{c['map_75']:.4f}",
                        f"{c['mar_500']:.4f}",
                        f"{s['f1_50']:.4f}",
                        f"{s['precision_50']:.4f}",
                        f"{s['recall_50']:.4f}",
                        f"{s['neg_fp_rate']*100:.2f}%",
                        f"{s['specificity']*100:.2f}%",
                    ]
                )

        p_csv = tables_dir / f"master_metrics_{split}.csv"
        p_md = tables_dir / f"master_metrics_{split}.md"
        _write_csv(p_csv, list(csv_rows[0].keys()), csv_rows)
        _write_md_table(
            p_md,
            f"Master Cross-Fraction Evaluation Metrics — {split.upper()} Split (N=2,668)",
            [
                "Fraction (Train N)", "Mode", "Conf", "RSNA Off", "Δ vs Base (boot)", "% Base@100",
                "RSNA Pos", "TN=1", "mAP@50:95", "mAP@50", "mAP@75", "mAR@500",
                "F1@50", "Prec@50", "Rec@50", "Neg FP%", "Spec%",
            ],
            md_rows,
            footer=(foot_note + "\n\nSignificance flags on Δ RSNA Official come from two-sided 10,000-resample paired ratio bootstrap (`*` p<0.05, `**` p<0.01, `***` p<0.001, `ns` not significant).").strip(),
        )
        saved.extend([p_csv, p_md])

    # 2. Pairwise statistical tests tables (valid & test)
    for split in ("test", "valid"):
        csv_rows = []
        md_rows = []
        for frac in fracs:
            star = "*" if frac in data["non_rsna_ckpt_fractions"] else ""
            for key, ma, mb in PAIRWISE_SPECS:
                comp = stat_res["pairwise"][split][frac][key]
                bo = comp["official_bootstrap"]
                bp = comp["positive_bootstrap"]
                pw = comp["positive_wilcoxon"]
                mc = comp["all_images_mcnemar"]
                floor_p = 2.0 / (bo["n_bootstrap"] + 1)

                csv_rows.append(
                    {
                        "fraction_pct": frac,
                        "comparison": key,
                        "mode_a": ma,
                        "mode_b": mb,
                        "official_mean_a": f"{bo['mean_a']:.6f}",
                        "official_mean_b": f"{bo['mean_b']:.6f}",
                        "official_diff": f"{bo['observed_diff']:+.6f}",
                        "official_ci_lower": f"{bo['ci_lower']:+.6f}",
                        "official_ci_upper": f"{bo['ci_upper']:+.6f}",
                        "official_boot_p": f"{bo['p_value_bootstrap']:.6f}",
                        "official_prob_a_gt_b": f"{bo['prob_a_gt_b']:.4f}",
                        "official_sig_005": bo["significant_005"],
                        "pos_diff": f"{bp['observed_diff']:+.6f}",
                        "pos_ci_lower": f"{bp['ci_lower']:+.6f}",
                        "pos_ci_upper": f"{bp['ci_upper']:+.6f}",
                        "pos_boot_p": f"{bp['p_value_bootstrap']:.6f}",
                        "pos_wilcoxon_stat": f"{pw['statistic']:.1f}",
                        "pos_wilcoxon_p": f"{pw['p_value']:.6g}",
                        "pos_wilcoxon_sig_005": pw["significant_005"],
                        "mcnemar_stat": f"{mc['statistic']:.4f}",
                        "mcnemar_p": f"{mc['p_value']:.6g}",
                        "mcnemar_sig_005": mc["significant_005"],
                        "mcnemar_a_right_b_wrong": mc["a_right_b_wrong"],
                        "mcnemar_a_wrong_b_right": mc["a_wrong_b_right"],
                    }
                )
                md_rows.append(
                    [
                        f"{frac}%{star}",
                        f"`{ma} vs {mb}`",
                        f"{bo['observed_diff']:+.4f}",
                        f"[{bo['ci_lower']:+.4f}, {bo['ci_upper']:+.4f}]",
                        f"{_fmt_p(bo['p_value_bootstrap'], floor_p)} ({_sig_stars(bo['p_value_bootstrap'])})",
                        f"{bp['observed_diff']:+.4f} [{bp['ci_lower']:+.4f}, {bp['ci_upper']:+.4f}]",
                        f"{_fmt_p(pw['p_value'])} ({_sig_stars(pw['p_value'])})",
                        f"{_fmt_p(mc['p_value'])} ({_sig_stars(mc['p_value'])})",
                        f"{mc['a_right_b_wrong']} / {mc['a_wrong_b_right']}",
                    ]
                )

        p_csv = tables_dir / f"statistical_tests_summary_{split}.csv"
        p_md = tables_dir / f"statistical_tests_summary_{split}.md"
        _write_csv(p_csv, list(csv_rows[0].keys()), csv_rows)
        _write_md_table(
            p_md,
            f"Paired Statistical Tests Across Fractions — {split.upper()} Split (B=10,000)",
            [
                "Frac", "Comparison (A vs B)", "Δ RSNA Off", "RSNA Off 95% CI", "Boot p (Off)",
                "Δ Pos-Only [95% CI]", "Wilcoxon p (Pos)", "McNemar p (All)", "Disc (A/B)",
            ],
            md_rows,
            footer=foot_note,
        )
        saved.extend([p_csv, p_md])

    # 3. Intra-mode scaling tests (test split)
    csv_rows = []
    md_rows = []
    for mode in MODE_ORDER:
        for label, item in stat_res["scaling"]["test"][mode].items():
            bo = item["official_bootstrap"]
            bp = item["positive_bootstrap"]
            floor_p = 2.0 / (bo["n_bootstrap"] + 1)
            fa, fb = item["frac_a"], item["frac_b"]
            sa = "*" if fa in data["non_rsna_ckpt_fractions"] else ""
            sb = "*" if fb in data["non_rsna_ckpt_fractions"] else ""
            csv_rows.append(
                {
                    "mode": mode,
                    "comparison": label,
                    "frac_a": fa,
                    "frac_b": fb,
                    "rsna_off_a": f"{bo['mean_a']:.6f}",
                    "rsna_off_b": f"{bo['mean_b']:.6f}",
                    "delta_rsna_off": f"{bo['observed_diff']:+.6f}",
                    "ci_lower_off": f"{bo['ci_lower']:+.6f}",
                    "ci_upper_off": f"{bo['ci_upper']:+.6f}",
                    "boot_p_off": f"{bo['p_value_bootstrap']:.6f}",
                    "sig_off_005": bo["significant_005"],
                    "delta_rsna_pos": f"{bp['observed_diff']:+.6f}",
                    "ci_lower_pos": f"{bp['ci_lower']:+.6f}",
                    "ci_upper_pos": f"{bp['ci_upper']:+.6f}",
                    "wilcoxon_p_pos": f"{item['positive_wilcoxon_p']:.6g}",
                    "delta_coco_map_50_95": f"{item['delta_coco_map_50_95']:+.6f}",
                }
            )
            md_rows.append(
                [
                    f"`{mode}`",
                    f"{fa}%{sa} − {fb}%{sb}",
                    f"{bo['observed_diff']:+.4f}",
                    f"[{bo['ci_lower']:+.4f}, {bo['ci_upper']:+.4f}]",
                    f"{_fmt_p(bo['p_value_bootstrap'], floor_p)} ({_sig_stars(bo['p_value_bootstrap'])})",
                    f"{bp['observed_diff']:+.4f} [{bp['ci_lower']:+.4f}, {bp['ci_upper']:+.4f}]",
                    f"{_fmt_p(item['positive_wilcoxon_p'])} ({_sig_stars(item['positive_wilcoxon_p'])})",
                    f"{item['delta_coco_map_50_95']:+.4f}",
                ]
            )
    p_csv = tables_dir / "scaling_tests_intra_mode_test.csv"
    p_md = tables_dir / "scaling_tests_intra_mode_test.md"
    _write_csv(p_csv, list(csv_rows[0].keys()), csv_rows)
    _write_md_table(
        p_md,
        "Intra-Mode Data Scaling Significance Tests — TEST Split (B=10,000)",
        [
            "Mode", "Scaling Contrast", "Δ RSNA Off", "Off 95% CI", "Boot p (Off)",
            "Δ Pos-Only [95% CI]", "Wilcoxon p (Pos)", "Δ COCO mAP",
        ],
        md_rows,
        footer=foot_note,
    )
    saved.extend([p_csv, p_md])

    # 4. Training convergence & compute summary
    csv_rows = []
    md_rows = []
    total_wall_min = 0.0
    for frac in fracs:
        star = "*" if frac in data["non_rsna_ckpt_fractions"] else ""
        for mode in MODE_ORDER:
            r = data["runs"][frac][mode]
            h = r["history"]
            ev_t = data["evals"]["test"][frac][mode]
            ev_v = data["evals"]["valid"][frac][mode]
            wall = float(r["elapsed_minutes"] or 0.0)
            total_wall_min += wall
            gpu_hrs = 2.0 * wall / 60.0  # 2x Tesla T4 DDP
            gap_vt = float(ev_v["summary"]["rsna_score_official"]) - float(ev_t["summary"]["rsna_score_official"])

            csv_rows.append(
                {
                    "fraction_pct": frac,
                    "mode": mode,
                    "train_images": r["train_images"],
                    "train_pos": r["train_pos"],
                    "train_boxes": r["train_boxes"],
                    "patience": r["patience"],
                    "min_delta": r["min_delta"],
                    "last_logged_epoch": h["last_epoch"],
                    "completed_epochs": r["completed_epochs"],
                    "elapsed_minutes_2xT4": f"{wall:.2f}",
                    "gpu_hours_T4_equiv": f"{gpu_hrs:.2f}",
                    "peak_coco_epoch": h["peak_coco_epoch"],
                    "peak_coco_ema": f"{h['peak_coco_ema']:.6f}" if h["peak_coco_ema"] is not None else "",
                    "peak_rsna_epoch": h["peak_rsna_epoch"],
                    "peak_rsna_ema": f"{h['peak_rsna_ema']:.6f}" if h["peak_rsna_ema"] is not None else "",
                    "epoch_lag_rsna_minus_coco": h["epoch_lag"],
                    "eval_valid_rsna_off": f"{ev_v['summary']['rsna_score_official']:.6f}",
                    "eval_test_rsna_off": f"{ev_t['summary']['rsna_score_official']:.6f}",
                    "val_minus_test_gap": f"{gap_vt:+.6f}",
                    "evaluated_checkpoint": ev_t["checkpoint_name"],
                    "git_commit": r["git_commit"],
                    "manifest_sha256_short": data["manifest_sha256"][:16],
                }
            )
            md_rows.append(
                [
                    f"{frac}%{star}",
                    f"`{mode}`",
                    f"{r['train_images']:,} ({r['train_pos']:,} pos)",
                    f"{r['patience']} / {r['min_delta']}",
                    str(h["last_epoch"]),
                    f"{wall/60:.2f}h ({gpu_hrs:.1f} GPU-h)",
                    f"ep {h['peak_coco_epoch']} ({h['peak_coco_ema']:.4f})",
                    f"ep {h['peak_rsna_epoch']} ({h['peak_rsna_ema']:.4f})",
                    f"+{h['epoch_lag']}" if (h["epoch_lag"] is not None and h["epoch_lag"] >= 0) else str(h["epoch_lag"]),
                    f"{gap_vt:+.4f}",
                    f"`{ev_t['checkpoint_name']}`",
                    f"`{r['git_commit']}`",
                ]
            )
    p_csv = tables_dir / "training_convergence_summary.csv"
    p_md = tables_dir / "training_convergence_summary.md"
    _write_csv(p_csv, list(csv_rows[0].keys()), csv_rows)
    _write_md_table(
        p_md,
        f"Training Convergence, Checkpoint Selection & Compute Summary (Total: {total_wall_min/60:.1f}h wall / {2*total_wall_min/60:.1f} T4 GPU-hours)",
        [
            "Frac", "Mode", "Train Set", "Pat / δ", "Stop Ep", "Wall Time (2×T4)",
            "Peak COCO EMA", "Peak RSNA EMA", "Lag (ep)", "Val−Test", "Eval Checkpoint", "Commit",
        ],
        md_rows,
        footer=foot_note,
    )
    saved.extend([p_csv, p_md])

    # 5. Per-IoU matrix (test)
    csv_rows = []
    md_rows = []
    for frac in fracs:
        star = "*" if frac in data["non_rsna_ckpt_fractions"] else ""
        for mode in MODE_ORDER:
            s = data["evals"]["test"][frac][mode]["summary"]
            pi = s["per_iou_official"]
            row_c: dict[str, Any] = {"fraction_pct": frac, "mode": mode}
            row_m = [f"{frac}%{star}", f"`{mode}`"]
            for iou in RSNA_IOUS:
                row_c[f"iou_{iou}"] = f"{pi[iou]:.6f}"
                row_m.append(f"{pi[iou]:.4f}")
            drop = pi["0.40"] - pi["0.75"]
            ratio = 100.0 * pi["0.75"] / pi["0.40"] if pi["0.40"] > 0 else 0.0
            row_c["mean_official"] = f"{s['rsna_score_official']:.6f}"
            row_c["drop_40_to_75"] = f"{drop:.6f}"
            row_c["retention_75_over_40_pct"] = f"{ratio:.2f}"
            row_m.extend([f"{s['rsna_score_official']:.4f}", f"{ratio:.1f}%"])
            csv_rows.append(row_c)
            md_rows.append(row_m)
    p_csv = tables_dir / "per_iou_matrix_test.csv"
    p_md = tables_dir / "per_iou_matrix_test.md"
    _write_csv(p_csv, list(csv_rows[0].keys()), csv_rows)
    _write_md_table(
        p_md,
        "Per-IoU Threshold Official RSNA Scores — TEST Split",
        ["Frac", "Mode", *[f"IoU {t}" for t in RSNA_IOUS], "Mean (Off)", "Retain 75/40"],
        md_rows,
        footer=foot_note,
    )
    saved.extend([p_csv, p_md])

    # 6. Data-equivalence / relative efficiency analysis (test)
    csv_rows = []
    md_rows = []
    base100_rsna = float(data["evals"]["test"][max_frac]["baseline"]["summary"]["rsna_score_official"])
    base100_coco = float(data["evals"]["test"][max_frac]["baseline"]["coco"]["map_50_95"])
    for frac in fracs:
        star = "*" if frac in data["non_rsna_ckpt_fractions"] else ""
        base_f_rsna = float(data["evals"]["test"][frac]["baseline"]["summary"]["rsna_score_official"])
        for mode in MODE_ORDER:
            own100_rsna = float(data["evals"]["test"][max_frac][mode]["summary"]["rsna_score_official"])
            own100_coco = float(data["evals"]["test"][max_frac][mode]["coco"]["map_50_95"])
            cur_rsna = float(data["evals"]["test"][frac][mode]["summary"]["rsna_score_official"])
            cur_coco = float(data["evals"]["test"][frac][mode]["coco"]["map_50_95"])
            csv_rows.append(
                {
                    "fraction_pct": frac,
                    "mode": mode,
                    "rsna_official": f"{cur_rsna:.6f}",
                    "pct_of_baseline_100_rsna": f"{100*cur_rsna/base100_rsna:.2f}",
                    "pct_of_own_100_rsna": f"{100*cur_rsna/own100_rsna:.2f}",
                    "pct_of_same_frac_baseline_rsna": f"{100*cur_rsna/base_f_rsna:.2f}",
                    "coco_map_50_95": f"{cur_coco:.6f}",
                    "pct_of_baseline_100_coco": f"{100*cur_coco/base100_coco:.2f}",
                    "pct_of_own_100_coco": f"{100*cur_coco/own100_coco:.2f}",
                }
            )
            md_rows.append(
                [
                    f"{frac}%{star}",
                    f"`{mode}`",
                    f"{cur_rsna:.4f}",
                    f"{100*cur_rsna/base100_rsna:.1f}%",
                    f"{100*cur_rsna/own100_rsna:.1f}%",
                    f"{100*cur_rsna/base_f_rsna:.1f}%",
                    f"{cur_coco:.4f}",
                    f"{100*cur_coco/base100_coco:.1f}%",
                    f"{100*cur_coco/own100_coco:.1f}%",
                ]
            )
    p_csv = tables_dir / "data_equivalence_analysis_test.csv"
    p_md = tables_dir / "data_equivalence_analysis_test.md"
    _write_csv(p_csv, list(csv_rows[0].keys()), csv_rows)
    _write_md_table(
        p_md,
        "Data Efficiency & Relative Retention Analysis — TEST Split",
        [
            "Frac", "Mode", "RSNA Off", "% Base@100", "% Own@100", "% Same-Frac Base",
            "COCO mAP", "% Base@100 (COCO)", "% Own@100 (COCO)",
        ],
        md_rows,
        footer=foot_note,
    )
    saved.extend([p_csv, p_md])

    return saved


# ---------------------------------------------------------------------------
# Publication-grade 300-DPI figures
# ---------------------------------------------------------------------------

def plot_scaling_curves(data: dict[str, Any], split: str, out_path: Path) -> None:
    plt = _configure_matplotlib()
    fracs = data["fractions"]
    xs = np.arange(len(fracs), dtype=float)
    non_rsna = set(data["non_rsna_ckpt_fractions"])

    panels = [
        ("(a) RSNA Official mAP@[0.40:0.75]", lambda ev: ev["summary"]["rsna_score_official"], ".4f", "Score (higher ↑)", False, (0.130, 0.242 if split == "valid" else 0.212)),
        ("(b) RSNA Positive-Only mAP@[0.40:0.75]", lambda ev: ev["summary"]["rsna_score_pos"], ".4f", "Score (higher ↑)", False, (0.170, 0.308)),
        ("(c) COCO mAP@50:95 (Threshold-Free)", lambda ev: ev["coco"]["map_50_95"], ".4f", "mAP (higher ↑)", False, (0.092, 0.160 if split == "valid" else 0.150)),
        ("(d) COCO mAP@50", lambda ev: ev["coco"]["map_50"], ".4f", "mAP@50 (higher ↑)", False, (0.258, 0.392 if split == "valid" else 0.376)),
        ("(e) Box F1@50", lambda ev: ev["summary"]["f1_50"], ".4f", "F1 (higher ↑)", False, (0.332, 0.440 if split == "valid" else 0.422)),
        ("(f) Negative CXR False Positive Rate", lambda ev: ev["summary"]["neg_fp_rate"] * 100.0, ".2f%", "Neg FP Rate % (lower ↓)", True, (3.8, 17.5)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.6))
    axes_flat = axes.ravel()

    for ax, (title, fn, fmt, ylabel, lower_better, ylim_hint) in zip(axes_flat, panels):
        all_vals = []
        series: dict[str, list[float]] = {}
        for mode in MODE_ORDER:
            ys = [float(fn(data["evals"][split][f][mode])) for f in fracs]
            series[mode] = ys
            all_vals.extend(ys)

        vmin, vmax = min(all_vals), max(all_vals)
        pad = max((vmax - vmin) * 0.28, 0.01 if not fmt.endswith("%") else 1.6)
        y_lo = min(ylim_hint[0], vmin - pad)
        y_hi = max(ylim_hint[1], vmax + pad)
        ax.set_ylim(y_lo, y_hi)

        # Plot connecting lines first, then markers (solid for best_rsna, hollow for best_total)
        for mode in MODE_ORDER:
            st = MODE_STYLE[mode]
            ys = series[mode]
            ax.plot(xs, ys, color=st["color"], linewidth=2.2, label=st["label"], zorder=3, alpha=0.92)
            for xi, f, y in zip(xs, fracs, ys):
                is_alt = f in non_rsna
                ax.plot(
                    xi, y,
                    marker=st["marker"],
                    markersize=8.0,
                    color=st["color"],
                    markerfacecolor="#FFFFFF" if is_alt else st["color"],
                    markeredgewidth=2.0 if is_alt else 0.8,
                    markeredgecolor=st["color"] if is_alt else "#FFFFFF",
                    zorder=4,
                )

        # De-collided numeric value labels at each fraction
        for i, f in enumerate(fracs):
            raw_ys = [series[m][i] for m in MODE_ORDER]
            adj_ys = _decollide_y_positions(raw_ys, y_lo, y_hi, min_sep_frac=0.095, pad_frac=0.055)
            # Small horizontal shift right/left on edges so labels stay inside axes cleanly
            dx = 0.07 if i < len(fracs) - 1 else -0.07
            ha = "left" if i < len(fracs) - 1 else "right"
            for m, ry, ay in zip(MODE_ORDER, raw_ys, adj_ys):
                txt = f"{ry:.2f}%" if fmt.endswith("%") else format(ry, fmt)
                if abs(ay - ry) > 0.025 * (y_hi - y_lo):
                    ax.plot([xs[i], xs[i] + dx * 0.75], [ry, ay], color=MODE_STYLE[m]["color"], lw=0.65, alpha=0.55, zorder=2)
                ax.text(
                    xs[i] + dx, ay, txt,
                    fontsize=7.6, fontweight="bold",
                    color=MODE_STYLE[m]["text_color"],
                    ha=ha, va="center",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.72),
                    zorder=5,
                )

        if f_alt_list := [i for i, f in enumerate(fracs) if f in non_rsna]:
            for idx_alt in f_alt_list:
                ax.axvspan(idx_alt - 0.18, idx_alt + 0.18, color="#F1F5F9", alpha=0.75, zorder=0)

        ax.set_xlim(-0.32, len(fracs) - 0.58)
        ax.set_xticks(xs)
        ax.set_xticklabels([_frac_tick_label(data, f) for f in fracs], fontsize=8.8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, fontsize=9.8, handlelength=2.6)
    fig.suptitle(
        f"Cross-Fraction Data-Efficiency Scaling Curves — {split.upper()} Split (N = 2,668 CXRs)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    fn_txt = _footnote_text(data, "Confidence thresholds frozen from validation split sweep.", show_hollow_note=True)
    if fn_txt:
        fig.text(0.5, 0.012, fn_txt, ha="center", va="bottom", fontsize=8.0, color="#475569", style="italic")

    fig.tight_layout(rect=(0.0, 0.032, 1.0, 0.905))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_delta_vs_baseline_ci(data: dict[str, Any], stat_res: dict[str, Any], split: str, out_path: Path) -> None:
    plt = _configure_matplotlib()
    fracs = data["fractions"]
    xs = np.arange(len(fracs), dtype=float)
    non_rsna = set(data["non_rsna_ckpt_fractions"])

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5))
    specs = [
        (axes[0], "(a) Δ RSNA Official mAP@[0.40:0.75] vs Baseline", "official_bootstrap", "p_value_bootstrap", "N = 2,668 images (ratio bootstrap, B = 10,000)"),
        (axes[1], "(b) Δ RSNA Positive-Only mAP@[0.40:0.75] vs Baseline", "positive_bootstrap", "wilcoxon", "N = 601 positive images (95% CI, Wilcoxon p)"),
    ]
    offsets = {"ssl": -0.15, "supervised": +0.15}

    for ax, title, boot_key, p_mode, subtitle in specs:
        ax.axhline(0.0, color="#475569", linestyle="--", linewidth=1.2, zorder=1, label="Baseline (Δ = 0)")
        for idx_alt in [i for i, f in enumerate(fracs) if f in non_rsna]:
            ax.axvspan(idx_alt - 0.34, idx_alt + 0.34, color="#F1F5F9", alpha=0.8, zorder=0)

        ymins, ymaxs = [0.0], [0.0]
        for mode in ("ssl", "supervised"):
            st = MODE_STYLE[mode]
            dx = offsets[mode]
            diffs, lo_err, hi_err, pvals = [], [], [], []
            for f in fracs:
                comp = stat_res["pairwise"][split][f][f"{mode}_vs_baseline"]
                b = comp[boot_key]
                d = b["observed_diff"]
                diffs.append(d)
                lo_err.append(d - b["ci_lower"])
                hi_err.append(b["ci_upper"] - d)
                ymins.append(b["ci_lower"])
                ymaxs.append(b["ci_upper"])
                pvals.append(b["p_value_bootstrap"] if p_mode == "p_value_bootstrap" else comp["positive_wilcoxon"]["p_value"])

            # Soft connecting trajectory behind error bars
            ax.plot(xs + dx, diffs, color=st["color"], linewidth=1.5, linestyle=":", alpha=0.7, zorder=2)

            for i, f in enumerate(fracs):
                is_alt = f in non_rsna
                ax.errorbar(
                    xs[i] + dx, diffs[i],
                    yerr=[[lo_err[i]], [hi_err[i]]],
                    fmt=st["marker"],
                    color=st["color"],
                    ecolor=st["color"],
                    elinewidth=2.0,
                    capsize=5.0,
                    capthick=1.6,
                    markersize=8.2,
                    markerfacecolor="#FFFFFF" if is_alt else st["color"],
                    markeredgewidth=2.0 if is_alt else 0.9,
                    markeredgecolor=st["color"] if is_alt else "#FFFFFF",
                    label=f"{st['short']} − Baseline" if i == 0 else None,
                    zorder=4,
                )
                stars = _sig_stars(pvals[i])
                lbl = f"{diffs[i]:+.4f}\n({stars})"
                if diffs[i] >= 0:
                    y_txt = diffs[i] + hi_err[i] + 0.0045
                    va = "bottom"
                else:
                    y_txt = diffs[i] - lo_err[i] - 0.0045
                    va = "top"
                ax.text(
                    xs[i] + dx, y_txt, lbl,
                    ha="center", va=va, fontsize=7.6, fontweight="bold",
                    color=st["text_color"], zorder=5,
                )

        span = max(max(ymaxs) - min(ymins), 0.06)
        ax.set_ylim(min(ymins) - 0.25 * span, max(ymaxs) + 0.25 * span)
        ax.set_xticks(xs)
        ax.set_xticklabels([_frac_tick_label(data, f) for f in fracs], fontsize=9.0)
        ax.set_xlim(-0.52, len(fracs) - 0.48)
        ax.set_ylabel("Paired Difference Δ (Model − Baseline)")
        ax.set_title(f"{title}\n{subtitle}", fontsize=10.5, pad=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, fontsize=9.5)
    fig.suptitle(
        f"Performance Gap Relative to Baseline (95% Paired Bootstrap CI) — {split.upper()} Split",
        fontsize=13.0, fontweight="bold", y=0.985,
    )
    fn_txt = _footnote_text(
        data,
        "Error bars = 95% percentile paired bootstrap CI. * p<0.05, ** p<0.01, *** p<0.001, ns = not significant.",
        show_hollow_note=True,
    )
    fig.text(0.5, 0.012, fn_txt, ha="center", va="bottom", fontsize=7.9, color="#475569", style="italic")

    fig.tight_layout(rect=(0.0, 0.036, 1.0, 0.885))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_data_scaling_gain(data: dict[str, Any], stat_res: dict[str, Any], out_path: Path) -> None:
    plt = _configure_matplotlib()
    contrasts = [("frac75_vs_frac25", "75% − 25%\n(3× data)"), ("frac100_vs_frac25", "100% − 25%\n(4× data)")]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9))
    xs = np.arange(len(contrasts), dtype=float)
    width = 0.25
    bar_offsets = {"baseline": -width, "ssl": 0.0, "supervised": +width}

    panel_specs = [
        (axes[0], "(a) Δ RSNA Official (95% Boot CI)", "official"),
        (axes[1], "(b) Δ RSNA Positive-Only (95% Boot CI)", "pos"),
        (axes[2], "(c) Δ COCO mAP@50:95", "coco"),
    ]

    for ax, title, kind in panel_specs:
        ax.axhline(0.0, color="#475569", linestyle="--", lw=1.1, zorder=1)
        ymins, ymaxs = [0.0], [0.0]
        for mode in MODE_ORDER:
            st = MODE_STYLE[mode]
            dx = bar_offsets[mode]
            vals, lo_e, hi_e, stars_list = [], [], [], []
            for key, _ in contrasts:
                item = stat_res["scaling"]["test"][mode][key]
                if kind == "official":
                    b = item["official_bootstrap"]
                    v = b["observed_diff"]
                    vals.append(v)
                    lo_e.append(v - b["ci_lower"])
                    hi_e.append(b["ci_upper"] - v)
                    stars_list.append(_sig_stars(b["p_value_bootstrap"]))
                    ymins.append(b["ci_lower"])
                    ymaxs.append(b["ci_upper"])
                elif kind == "pos":
                    b = item["positive_bootstrap"]
                    v = b["observed_diff"]
                    vals.append(v)
                    lo_e.append(v - b["ci_lower"])
                    hi_e.append(b["ci_upper"] - v)
                    stars_list.append(_sig_stars(item["positive_wilcoxon_p"]))
                    ymins.append(b["ci_lower"])
                    ymaxs.append(b["ci_upper"])
                else:
                    v = item["delta_coco_map_50_95"]
                    vals.append(v)
                    lo_e.append(0.0)
                    hi_e.append(0.0)
                    stars_list.append("")
                    ymins.append(v)
                    ymaxs.append(v)

            bars = ax.bar(xs + dx, vals, width=width * 0.9, color=st["color"], alpha=0.88, label=st["label"], zorder=3, edgecolor="#FFFFFF", lw=0.7)
            if kind in ("official", "pos"):
                ax.errorbar(xs + dx, vals, yerr=[lo_e, hi_e], fmt="none", ecolor="#1E293B", elinewidth=1.4, capsize=3.5, zorder=4)

            for i, (bar, v, le, he, s_txt) in enumerate(zip(bars, vals, lo_e, hi_e, stars_list)):
                lbl = f"{v:+.4f}\n({s_txt})" if s_txt else f"{v:+.4f}"
                if v >= 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, v + he + 0.0025, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=st["text_color"])
                else:
                    ax.text(bar.get_x() + bar.get_width() / 2, v - le - 0.0025, lbl, ha="center", va="top", fontsize=7.6, fontweight="bold", color=st["text_color"])

        span = max(max(ymaxs) - min(ymins), 0.03)
        ax.set_ylim(min(ymins) - 0.28 * span, max(ymaxs) + 0.28 * span)
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in contrasts], fontsize=9.2)
        ax.set_ylabel("Intra-Mode Gain Δ")
        ax.set_title(title, pad=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=3, fontsize=9.4)
    fig.suptitle(
        "Intra-Mode Benefit of Scaling Labeled Data (3× and 4× vs 25% Regime) — TEST Split",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.012,
        "Swapped backbones (SSL & Supervised) gain substantially with 3×–4× more labeled CXRs, whereas COCO-pretrained Baseline saturates early.",
        ha="center", va="bottom", fontsize=8.0, color="#475569", style="italic",
    )
    fig.tight_layout(rect=(0.0, 0.036, 1.0, 0.875))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_valid_vs_test_and_peak_ema(data: dict[str, Any], out_path: Path) -> None:
    plt = _configure_matplotlib()
    fracs = data["fractions"]
    xs = np.arange(len(fracs), dtype=float)
    non_rsna = set(data["non_rsna_ckpt_fractions"])

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2))

    # (a) True Peak Validation RSNA Official (EMA) from metrics.csv
    ax = axes[0]
    series_pk = {m: [float(data["runs"][f][m]["history"]["peak_rsna_ema"]) for f in fracs] for m in MODE_ORDER}
    all_pk = [v for ys in series_pk.values() for v in ys]
    ylo, yhi = min(all_pk) - 0.016, max(all_pk) + 0.016
    ax.set_ylim(ylo, yhi)
    for m in MODE_ORDER:
        st = MODE_STYLE[m]
        ax.plot(xs, series_pk[m], color=st["color"], marker=st["marker"], ms=7.8, lw=2.2, label=st["label"], markeredgecolor="#FFFFFF", markeredgewidth=0.7)
    for i in range(len(fracs)):
        ry = [series_pk[m][i] for m in MODE_ORDER]
        ay = _decollide_y_positions(ry, ylo, yhi, min_sep_frac=0.09)
        dx = 0.08 if i < len(fracs) - 1 else -0.08
        ha = "left" if i < len(fracs) - 1 else "right"
        for m, r_v, a_v in zip(MODE_ORDER, ry, ay):
            ax.text(
                xs[i] + dx, a_v, f"{r_v:.4f}",
                fontsize=7.6, fontweight="bold", color=MODE_STYLE[m]["text_color"],
                ha=ha, va="center",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.80),
                zorder=5,
            )
    ax.set_xlim(-0.30, len(fracs) - 0.58)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{f}%\n({data['runs'][f]['baseline']['train_images']:,})" for f in fracs], fontsize=8.6)
    ax.set_ylabel("RSNA Official mAP@[0.40:0.75]")
    ax.set_title("(a) True Peak Val RSNA (EMA)\nfrom metrics.csv (all fractions comparable)", fontsize=10.3, pad=8)

    # (b) Evaluated checkpoint: Valid (dashed) vs Test (solid)
    ax = axes[1]
    for idx_alt in [i for i, f in enumerate(fracs) if f in non_rsna]:
        ax.axvspan(idx_alt - 0.22, idx_alt + 0.22, color="#F1F5F9", alpha=0.8, zorder=0)
    for m in MODE_ORDER:
        st = MODE_STYLE[m]
        yv = [float(data["evals"]["valid"][f][m]["summary"]["rsna_score_official"]) for f in fracs]
        yt = [float(data["evals"]["test"][f][m]["summary"]["rsna_score_official"]) for f in fracs]
        ax.plot(xs, yv, color=st["color"], ls="--", lw=1.7, alpha=0.78, marker=st["marker"], ms=5.5)
        ax.plot(xs, yt, color=st["color"], ls="-", lw=2.2, marker=st["marker"], ms=7.2)
        ax.fill_between(xs, yt, yv, color=st["color"], alpha=0.09)
    # Custom line-style legend inside panel (b)
    from matplotlib.lines import Line2D
    ls_handles = [
        Line2D([0], [0], color="#334155", lw=1.8, ls="--", label="Valid split"),
        Line2D([0], [0], color="#334155", lw=2.2, ls="-", label="Test split"),
    ]
    ax.legend(handles=ls_handles, loc="upper left", fontsize=8.4)
    ax.set_ylim(0.142, 0.238)
    ax.set_xticks(xs)
    ax.set_xticklabels([_frac_tick_label(data, f) for f in fracs], fontsize=8.6)
    ax.set_ylabel("RSNA Official mAP@[0.40:0.75]")
    ax.set_title("(b) Generalization Gap: Valid vs Test\n(shaded = Val − Test drop)", fontsize=10.3, pad=8)

    # (c) Dumbbell chart: Peak COCO Epoch vs Peak RSNA Epoch (all 12 runs)
    ax = axes[2]
    y_labels = []
    y_pos = []
    pos_idx = 0
    for f in fracs:
        for m in MODE_ORDER:
            h = data["runs"][f][m]["history"]
            ep_c = h["peak_coco_epoch"]
            ep_r = h["peak_rsna_epoch"]
            ep_s = h["last_epoch"]
            st = MODE_STYLE[m]
            ax.plot([ep_c, ep_r], [pos_idx, pos_idx], color=st["color"], lw=2.4, alpha=0.85, zorder=2)
            ax.scatter(ep_c, pos_idx, color="#FFFFFF", edgecolor=st["color"], s=52, lw=1.8, zorder=3, label="Peak COCO epoch" if pos_idx == 0 else None)
            ax.scatter(ep_r, pos_idx, color=st["color"], edgecolor="#FFFFFF", s=64, lw=0.7, zorder=4, label="Peak RSNA epoch" if pos_idx == 0 else None)
            ax.scatter(ep_s, pos_idx, color="#94A3B8", marker="|", s=85, lw=1.8, zorder=2, label="Early-stop epoch" if pos_idx == 0 else None)
            ax.text(max(ep_r, ep_s) + 0.8, pos_idx, f"+{ep_r - ep_c} ep", va="center", ha="left", fontsize=7.4, color=st["text_color"], fontweight="bold")
            star = "*" if f in non_rsna else ""
            y_labels.append(f"{f}%{star} {st['short'].split()[0]}")
            y_pos.append(pos_idx)
            pos_idx += 1
        pos_idx += 0.45  # subtle group spacer

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 36.5)
    ax.set_xlabel("Training Epoch (0-indexed)")
    ax.set_title("(c) Checkpoint Peak Lag (COCO → RSNA)\n& Early Stopping Epoch", fontsize=10.3, pad=8)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFFFFF", markeredgecolor="#334155", markeredgewidth=1.6, ms=6.5, label="Peak COCO"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#334155", ms=6.8, label="Peak RSNA"),
            Line2D([0], [0], marker="|", color="#64748B", ls="None", ms=8, markeredgewidth=1.8, label="Stop ep"),
        ],
        loc="lower left", fontsize=7.7,
    )

    lags = [
        int(data["runs"][f][m]["history"]["epoch_lag"])
        for f in fracs
        for m in MODE_ORDER
        if data["runs"][f][m]["history"]["epoch_lag"] is not None
    ]
    lag_note = f"+{min(lags)} to +{max(lags)} epoch lag" if lags else "epoch lag"

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, fontsize=9.6)
    fig.suptitle(
        "Validation–Test Generalization & Checkpoint-Selection Dynamics (Peak COCO vs Peak RSNA)",
        fontsize=13.0, fontweight="bold", y=0.985,
    )
    fn_txt = _footnote_text(
        data,
        f"Peak val RSNA (panel a) vs evaluated checkpoints (panel b); {lag_note} between peak COCO and peak RSNA (panel c).",
        show_hollow_note=False,
    )
    fig.text(0.5, 0.012, fn_txt, ha="center", va="bottom", fontsize=7.9, color="#475569", style="italic")

    fig.tight_layout(rect=(0.0, 0.036, 1.0, 0.885))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_per_iou_localization(data: dict[str, Any], out_path: Path) -> None:
    plt = _configure_matplotlib()
    fracs = data["fractions"]
    non_rsna = set(data["non_rsna_ckpt_fractions"])
    ious_f = [float(t) for t in RSNA_IOUS]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    all_v = []
    for f in fracs:
        for m in MODE_ORDER:
            pi = data["evals"]["test"][f][m]["summary"]["per_iou_official"]
            all_v.extend(pi[t] for t in RSNA_IOUS)
    y_hi = max(all_v) + 0.035

    panel_letters = ["(a)", "(b)", "(c)", "(d)"]
    for ax, letter, f in zip(axes_flat, panel_letters, fracs):
        star = "*" if f in non_rsna else ""
        n_img = data["runs"][f]["baseline"]["train_images"]
        for m in MODE_ORDER:
            st = MODE_STYLE[m]
            s = data["evals"]["test"][f][m]["summary"]
            ys = [float(s["per_iou_official"][t]) for t in RSNA_IOUS]
            mean_v = float(s["rsna_score_official"])
            ax.plot(
                ious_f, ys,
                color=st["color"], marker=st["marker"], ms=6.8, lw=2.2,
                markerfacecolor="#FFFFFF" if f in non_rsna else st["color"],
                markeredgewidth=1.8 if f in non_rsna else 0.7,
                markeredgecolor=st["color"] if f in non_rsna else "#FFFFFF",
                label=f"{st['short']} (mean={mean_v:.4f})",
            )
            ax.fill_between(ious_f, 0, ys, color=st["color"], alpha=0.05)

        # Annotate endpoints 0.40 and 0.75 with de-collision
        for x_end, t_key, dx, ha in [(0.40, "0.40", -0.008, "right"), (0.75, "0.75", +0.008, "left")]:
            ry = [float(data["evals"]["test"][f][m]["summary"]["per_iou_official"][t_key]) for m in MODE_ORDER]
            ay = _decollide_y_positions(ry, 0.0, y_hi, min_sep_frac=0.075, pad_frac=0.03)
            for m, av in zip(MODE_ORDER, ay):
                ax.text(x_end + dx, av, f"{data['evals']['test'][f][m]['summary']['per_iou_official'][t_key]:.3f}",
                        fontsize=7.3, fontweight="bold", color=MODE_STYLE[m]["text_color"], ha=ha, va="center")

        ax.set_xlim(0.355, 0.798)
        ax.set_ylim(0.0, y_hi)
        ax.set_xticks(ious_f)
        ax.set_xticklabels(RSNA_IOUS, fontsize=8.8)
        ax.set_title(f"{letter} Fraction {f}%{star}  (n_train = {n_img:,})", pad=7)
        ax.legend(loc="upper right", fontsize=8.2)

    axes[1, 0].set_xlabel("IoU Threshold")
    axes[1, 1].set_xlabel("IoU Threshold")
    axes[0, 0].set_ylabel("Official RSNA Score at IoU")
    axes[1, 0].set_ylabel("Official RSNA Score at IoU")

    fig.suptitle(
        "Localization Tightness Across IoU Thresholds (0.40 → 0.75) — TEST Split",
        fontsize=13.2, fontweight="bold", y=0.975,
    )
    fn_txt = _footnote_text(data, "Official RSNA metric averages equally across all 8 IoU thresholds.", show_hollow_note=True)
    fig.text(0.5, 0.012, fn_txt, ha="center", va="bottom", fontsize=8.0, color="#475569", style="italic")

    fig.tight_layout(rect=(0.0, 0.032, 1.0, 0.945))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_clinical_tradeoff(data: dict[str, Any], out_path: Path) -> None:
    plt = _configure_matplotlib()
    fracs = data["fractions"]
    non_rsna = set(data["non_rsna_ckpt_fractions"])

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.7), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # (a) Operating-point trajectory: Recall@50 (%) vs Neg FP Rate (%)
    ax = axes[0]
    for m in MODE_ORDER:
        st = MODE_STYLE[m]
        fp_pcts = [float(data["evals"]["test"][f][m]["summary"]["neg_fp_rate"]) * 100.0 for f in fracs]
        rec_pcts = [float(data["evals"]["test"][f][m]["summary"]["recall_50"]) * 100.0 for f in fracs]
        ax.plot(fp_pcts, rec_pcts, color=st["color"], lw=1.6, alpha=0.55, zorder=2)
        for i in range(len(fracs) - 1):
            ax.annotate(
                "", xy=(fp_pcts[i + 1], rec_pcts[i + 1]), xytext=(fp_pcts[i], rec_pcts[i]),
                arrowprops=dict(arrowstyle="-|>", color=st["color"], lw=1.2, alpha=0.65, shrinkA=6, shrinkB=6),
                zorder=2,
            )
        for f, x, y in zip(fracs, fp_pcts, rec_pcts):
            is_alt = f in non_rsna
            sz = 65 + (f - 25) * 1.15
            ax.scatter(
                x, y, s=sz, marker=st["marker"],
                facecolor="#FFFFFF" if is_alt else st["color"],
                edgecolor=st["color"] if is_alt else "#FFFFFF",
                linewidth=1.9 if is_alt else 0.8,
                label=st["label"] if f == 100 else None,
                zorder=4,
            )

    # Clean non-overlapping label offsets for operating-point trajectory
    text_offsets = {
        ("baseline", 25): (-30, 8),
        ("baseline", 50): (-12, 10),
        ("baseline", 75): (9, -11),
        ("baseline", 100): (9, -10),
        ("ssl", 25): (-12, -16),
        ("ssl", 50): (-34, -10),
        ("ssl", 75): (-28, 9),
        ("ssl", 100): (-32, 8),
        ("supervised", 25): (8, -9),
        ("supervised", 50): (9, -4),
        ("supervised", 75): (-28, 9),
        ("supervised", 100): (8, 8),
    }
    for m in MODE_ORDER:
        st = MODE_STYLE[m]
        for f in fracs:
            x = float(data["evals"]["test"][f][m]["summary"]["neg_fp_rate"]) * 100.0
            y = float(data["evals"]["test"][f][m]["summary"]["recall_50"]) * 100.0
            ox, oy = text_offsets.get((m, f), (6, 6))
            star = "*" if f in non_rsna else ""
            ax.annotate(
                f"{f}%{star}", xy=(x, y), xytext=(ox, oy), textcoords="offset points",
                fontsize=7.6, fontweight="bold", color=st["text_color"],
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.78),
                arrowprops=dict(arrowstyle="-", color=st["color"], lw=0.6, alpha=0.55),
                zorder=5,
            )

    ax.annotate(
        "Ideal zone\n(high recall, low FP)",
        xy=(5.4, 47.0), fontsize=8.0, color="#059669", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#A7F3D0"),
    )
    ax.set_xlim(4.8, 16.4)
    ax.set_ylim(27.5, 49.5)
    ax.set_xlabel("Negative CXR False Positive Rate (%)  [lower is safer ↓]")
    ax.set_ylabel("Box Recall@50 on Positive CXRs (%)  [higher ↑]")
    ax.set_title("(a) Clinical Sensitivity vs Specificity Trade-Off\n(marker size scales with data fraction)", pad=8)
    ax.legend(loc="lower right", fontsize=8.3)

    # (b) Image-level Positive Matches (of 601) & Negative FP count (of 2,067) across all 12 runs
    ax = axes[1]
    bar_x = []
    bar_labels = []
    pos_matched, neg_fp = [], []
    cur_x = 0.0
    group_centers = []
    for f in fracs:
        gx = []
        for m in MODE_ORDER:
            s = data["evals"]["test"][f][m]["summary"]
            bar_x.append(cur_x)
            gx.append(cur_x)
            short_tick = {"baseline": "Base", "ssl": "SSL", "supervised": "Sup"}[m]
            bar_labels.append(short_tick)
            pos_matched.append(int(s["num_pos_matched_images"]))
            neg_fp.append(int(s["num_neg_fp_images"]))
            cur_x += 0.9
        group_centers.append((np.mean(gx), f))
        cur_x += 0.65

    bx = np.array(bar_x)
    w = 0.38
    b1 = ax.bar(bx - w / 2, pos_matched, width=w, color="#10B981", edgecolor="#FFFFFF", lw=0.6, label="Matched Positive Images (out of 601)")
    b2 = ax.bar(bx + w / 2, neg_fp, width=w, color="#EF4444", edgecolor="#FFFFFF", lw=0.6, label="False Positive on Neg Images (out of 2,067)")

    for rect, v in zip(b1, pos_matched):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 4, str(v), ha="center", va="bottom", fontsize=6.6, color="#047857", fontweight="bold", rotation=90)
    for rect, v in zip(b2, neg_fp):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 4, str(v), ha="center", va="bottom", fontsize=6.6, color="#B91C1C", fontweight="bold", rotation=90)

    ax.set_xticks(bx)
    ax.set_xticklabels(bar_labels, fontsize=7.6, rotation=0)
    for gc, f in group_centers:
        star = "*" if f in non_rsna else ""
        ax.text(gc, -44, f"Frac {f}%{star}", ha="center", va="top", fontsize=8.6, fontweight="bold", color="#0F172A")
    ax.set_ylim(0, max(pos_matched) + 75)
    ax.set_ylabel("Number of Images")
    ax.set_title("(b) Image-Level Detection Counts (N = 2,668: 601 pos, 2,067 neg)", pad=8)
    ax.legend(loc="upper right", fontsize=8.2)
    ax.tick_params(axis="x", pad=3)

    fig.suptitle(
        "Clinical Operating Point & Image-Level Error Profile Across Data Fractions — TEST Split",
        fontsize=13.0, fontweight="bold", y=0.985,
    )
    max_f = max(fracs)
    fp_max = {m: int(data["evals"]["test"][max_f][m]["summary"]["num_neg_fp_images"]) for m in MODE_ORDER}
    best_fp_mode = min(MODE_ORDER, key=lambda m: fp_max[m])
    fp_summary = (
        f"At {max_f}%, {MODE_STYLE[best_fp_mode]['short']} records the lowest False Positive count "
        f"({fp_max['ssl']} SSL, {fp_max['baseline']} Baseline, {fp_max['supervised']} Supervised)."
    )
    fn_txt = _footnote_text(data, fp_summary, show_hollow_note=True)
    fig.text(0.5, 0.008, fn_txt, ha="center", va="bottom", fontsize=7.9, color="#475569", style="italic")

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.945))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_efficiency_heatmap(data: dict[str, Any], out_path: Path) -> None:
    plt = _configure_matplotlib()
    fracs = data["fractions"]
    max_frac = max(fracs)
    non_rsna = set(data["non_rsna_ckpt_fractions"])
    base100_rsna = float(data["evals"]["test"][max_frac]["baseline"]["summary"]["rsna_score_official"])

    panels = [
        ("(a) RSNA Official mAP@[0.40:0.75]\n(with % of Baseline@100%)", lambda ev: ev["summary"]["rsna_score_official"], "YlGnBu", True, ".4f"),
        ("(b) COCO mAP@50:95\n(Threshold-Free)", lambda ev: ev["coco"]["map_50_95"], "Blues", False, ".4f"),
        ("(c) Box F1@50\n(at Frozen Valid Threshold)", lambda ev: ev["summary"]["f1_50"], "Purples", False, ".4f"),
        ("(d) Specificity on Negative CXRs (%)\n(Higher = Fewer False Alarms)", lambda ev: ev["summary"]["specificity"] * 100.0, "Greens", False, ".2f%"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    mode_labels = [MODE_STYLE[m]["short"] for m in MODE_ORDER]
    row_labels = [f"{f}%{'*' if f in non_rsna else ''} ({data['runs'][f]['baseline']['train_images']:,})" for f in fracs]

    for ax, (title, fn, cmap, show_pct, fmt) in zip(axes.ravel(), panels):
        mat = np.array(
            [[float(fn(data["evals"]["test"][f][m])) for m in MODE_ORDER] for f in fracs],
            dtype=float,
        )
        vmin, vmax = mat.min(), mat.max()
        pad = (vmax - vmin) * 0.12 if vmax > vmin else 0.01
        im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=vmin - pad, vmax=vmax + pad * 0.6)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#CBD5E1")

        # Highlight row-wise best cell with crisp border
        for i in range(len(fracs)):
            best_j = int(np.argmax(mat[i]))
            for j in range(len(MODE_ORDER)):
                val = mat[i, j]
                norm_v = (val - (vmin - pad)) / max((vmax + pad * 0.6) - (vmin - pad), 1e-9)
                txt_col = "#FFFFFF" if norm_v > 0.62 else "#0F172A"
                main_str = f"{val:.2f}%" if fmt.endswith("%") else format(val, fmt)
                if show_pct:
                    sub_str = f"\n({100.0 * val / base100_rsna:.1f}%)"
                else:
                    sub_str = "\n[best]" if j == best_j else ""
                ax.text(
                    j, i, main_str + sub_str,
                    ha="center", va="center",
                    fontsize=9.4, fontweight="bold" if j == best_j else "normal",
                    color=txt_col,
                )
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((best_j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#0F172A", lw=2.0))

        ax.set_xticks(range(len(MODE_ORDER)))
        ax.set_xticklabels(mode_labels, fontsize=9.5, fontweight="bold")
        ax.set_yticks(range(len(fracs)))
        ax.set_yticklabels(row_labels, fontsize=9.0)
        ax.set_title(title, fontsize=10.5, pad=8)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8.0)

    fig.suptitle(
        "Cross-Fraction Performance & Data-Efficiency Matrix — TEST Split (Row Best Outlined)",
        fontsize=13.2, fontweight="bold", y=0.98,
    )
    fn_txt = _footnote_text(data, "Black outline marks the top-performing initialization mode within each data fraction.")
    fig.text(0.5, 0.012, fn_txt, ha="center", va="bottom", fontsize=8.0, color="#475569", style="italic")

    fig.tight_layout(rect=(0.0, 0.032, 1.0, 0.945))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves_overlay(data: dict[str, Any], out_path: Path) -> None:
    plt = _configure_matplotlib()
    fracs = data["fractions"]
    non_rsna = set(data["non_rsna_ckpt_fractions"])

    fig, axes = plt.subplots(2, len(fracs), figsize=(15.4, 7.2), sharex=True, sharey="row")
    if len(fracs) == 1:
        axes = axes[:, None]

    for col, f in enumerate(fracs):
        star = "*" if f in non_rsna else ""
        n_img = data["runs"][f]["baseline"]["train_images"]
        ax_r = axes[0, col]
        ax_c = axes[1, col]

        for m in MODE_ORDER:
            st = MODE_STYLE[m]
            h = data["runs"][f][m]["history"]
            eps = np.array(h["epochs"], dtype=float)
            rsna_y = np.array([np.nan if v is None else v for v in h["val_rsna_official"]], dtype=float)
            coco_y = np.array([np.nan if v is None else v for v in h["val_coco_map_50_95"]], dtype=float)

            ax_r.plot(eps, rsna_y, color=st["color"], lw=1.9, label=st["label"])
            if h["peak_rsna_epoch"] is not None:
                ax_r.scatter(h["peak_rsna_epoch"], h["peak_rsna_ema"], marker="*", s=110, color=st["color"], edgecolor="#0F172A", lw=0.6, zorder=5)

            ax_c.plot(eps, coco_y, color=st["color"], lw=1.9, label=st["label"])
            if h["peak_coco_epoch"] is not None:
                ax_c.scatter(h["peak_coco_epoch"], h["peak_coco_ema"], marker="*", s=110, color=st["color"], edgecolor="#0F172A", lw=0.6, zorder=5)

        ax_r.set_title(f"Fraction {f}%{star}  (n = {n_img:,})", fontsize=10.5, pad=6)
        ax_c.set_xlabel("Epoch")
        ax_r.set_ylim(0.0, 0.242)
        ax_c.set_ylim(0.0, 0.162)
        ax_c.set_xlim(0, 32)

    axes[0, 0].set_ylabel("Val RSNA Official (EMA)")
    axes[1, 0].set_ylabel("Val COCO mAP@50:95 (EMA)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([0], [0], marker="*", color="w", markerfacecolor="#334155", markeredgecolor="#0F172A", ms=10, label="Peak epoch (★)"))
    labels.append("Peak epoch (★)")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=4, fontsize=9.4)
    fig.suptitle(
        "Panoramic EMA Validation Learning Curves Across All 12 Experiments (metrics.csv)",
        fontsize=13.2, fontweight="bold", y=0.985,
    )
    fn_txt = _footnote_text(data, "Baseline converges much faster in epochs 0–5 due to intact COCO encoder–projector–decoder alignment.")
    fig.text(0.5, 0.012, fn_txt, ha="center", va="bottom", fontsize=8.0, color="#475569", style="italic")

    fig.tight_layout(rect=(0.0, 0.032, 1.0, 0.895))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_sweep_valid(data: dict[str, Any], out_path: Path) -> None:
    plt = _configure_matplotlib()
    fracs = data["fractions"]
    non_rsna = set(data["non_rsna_ckpt_fractions"])

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.8), sharex=True, sharey=True)
    panel_letters = ["(a)", "(b)", "(c)", "(d)"]

    for ax, letter, f in zip(axes.ravel(), panel_letters, fracs):
        star = "*" if f in non_rsna else ""
        for m in MODE_ORDER:
            st = MODE_STYLE[m]
            ev = data["evals"]["valid"][f][m]
            sweep = ev.get("threshold_sweep") or []
            if not sweep:
                continue
            thrs = [float(r["conf_threshold"]) for r in sweep]
            scores = [float(r["rsna_score_official"]) for r in sweep]
            opt_t = float(ev["summary"]["conf_threshold"])
            opt_s = float(ev["summary"]["rsna_score_official"])
            ax.plot(thrs, scores, color=st["color"], lw=2.1, marker=st["marker"], ms=4.5, label=f"{st['short']} (best={opt_t:.2f} → {opt_s:.4f})")
            ax.scatter([opt_t], [opt_s], s=110, marker="o", facecolor="#FFFFFF", edgecolor=st["color"], lw=2.2, zorder=5)

        ax.axvspan(0.28, 0.37, color="#FEF3C7", alpha=0.45, zorder=0, label="Optimal band (0.30–0.35)" if f == fracs[0] else None)
        ax.set_xlim(0.03, 0.82)
        ax.set_ylim(0.0, 0.245)
        ax.set_title(f"{letter} Fraction {f}%{star}", pad=6)
        ax.legend(loc="upper right", fontsize=8.0)

    axes[1, 0].set_xlabel("Confidence Threshold")
    axes[1, 1].set_xlabel("Confidence Threshold")
    axes[0, 0].set_ylabel("Validation RSNA Official Score")
    axes[1, 0].set_ylabel("Validation RSNA Official Score")

    fig.suptitle(
        "Confidence Threshold Calibration Stability Across Fractions — VALID Split",
        fontsize=13.2, fontweight="bold", y=0.975,
    )
    opt_confs = [float(data["evals"]["valid"][f][m]["summary"]["conf_threshold"]) for f in fracs for m in MODE_ORDER]
    fn_txt = _footnote_text(
        data,
        f"All {len(opt_confs)} models peak within conf = {min(opt_confs):.2f}–{max(opt_confs):.2f} (circles mark per-mode optima; frozen for test evaluation).",
        show_hollow_note=False,
    )
    fig.text(0.5, 0.012, fn_txt, ha="center", va="bottom", fontsize=8.0, color="#475569", style="italic")

    fig.tight_layout(rect=(0.0, 0.032, 1.0, 0.945))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Unified JSON & Bahasa Indonesia README summary
# ---------------------------------------------------------------------------

def write_readme_summary(
    data: dict[str, Any],
    stat_res: dict[str, Any],
    fig_paths: list[Path],
    table_paths: list[Path],
    out_dir: Path,
) -> Path:
    fracs = data["fractions"]
    non_rsna = set(data["non_rsna_ckpt_fractions"])
    total_wall = sum(float(data["runs"][f][m]["elapsed_minutes"] or 0.0) for f in fracs for m in MODE_ORDER)

    lines = [
        "# Ringkasan Analisis Lintas Fraksi (`25% → 50% → 75% → 100%`)",
        "",
        f"- **Split manifest SHA-256 (identik di semua fraksi):** `{data['manifest_sha256']}`",
        f"- **Total eksperimen:** {len(fracs) * len(MODE_ORDER)} run (`{len(fracs)}` fraksi × `3` mode, `seed=42`, natural distribution)",
        f"- **Total komputasi training:** `{total_wall/60:.1f}` jam *wall-time* (`2× Tesla T4 DDP` ≈ **`{2*total_wall/60:.1f}` T4 GPU-jam**)",
        f"- **Bootstrap berpasangan:** `B = 10,000` iterasi (`seed = 42`, *ratio-estimator* untuk `RSNA Official` pada `N = 2,668` citra)",
        "",
    ]

    if data["hyperparam_notes"]:
        lines.append("> **Catatan Metodologis Otomatis:**")
        for note in data["hyperparam_notes"]:
            lines.append(f"> - {note}")
        lines.append("> - Begitu retrain selesai dan folder fraksi diganti, jalankan ulang perintah di bagian bawah untuk memperbarui semua tabel & grafik secara otomatis tanpa tanda `*`.")
        lines.append("")
    else:
        lines.append("> **Status Checkpoint:** Seluruh 12 eksperimen seragam dievaluasi pada `checkpoint_best_rsna.pth` (EMA).")
        lines.append("")

    lines.extend([
        "## Perbandingan Cepat — `TEST` Split (`RSNA Official mAP@[0.40:0.75]`)",
        "",
        "| Fraksi | Baseline | SSL (CXR) | Δ SSL vs Base (95% CI, boot p) | Supervised | Δ Sup vs Base (95% CI, boot p) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for f in fracs:
        star = "*" if f in non_rsna else ""
        b_v = data["evals"]["test"][f]["baseline"]["summary"]["rsna_score_official"]
        s_v = data["evals"]["test"][f]["ssl"]["summary"]["rsna_score_official"]
        u_v = data["evals"]["test"][f]["supervised"]["summary"]["rsna_score_official"]
        sb = stat_res["pairwise"]["test"][f]["ssl_vs_baseline"]["official_bootstrap"]
        ub = stat_res["pairwise"]["test"][f]["supervised_vs_baseline"]["official_bootstrap"]
        floor_p = 2.0 / (sb["n_bootstrap"] + 1)
        lines.append(
            f"| **{f}%{star}** | {b_v:.4f} | {s_v:.4f} | "
            f"{sb['observed_diff']:+.4f} `[{sb['ci_lower']:+.4f}, {sb['ci_upper']:+.4f}]` (p={_fmt_p(sb['p_value_bootstrap'], floor_p)}, {_sig_stars(sb['p_value_bootstrap'])}) | "
            f"{u_v:.4f} | "
            f"{ub['observed_diff']:+.4f} `[{ub['ci_lower']:+.4f}, {ub['ci_upper']:+.4f}]` (p={_fmt_p(ub['p_value_bootstrap'], floor_p)}, {_sig_stars(ub['p_value_bootstrap'])}) |"
        )

    lines.extend([
        "",
        "## Daftar Grafik (`figures/`, 300 DPI)",
        "",
    ])
    for fp in fig_paths:
        lines.append(f"- `{fp.name}`")

    lines.extend([
        "",
        "## Daftar Tabel (`tables/`)",
        "",
    ])
    for tp in table_paths:
        lines.append(f"- `{tp.name}`")

    lines.extend([
        "",
        "## Perintah Re-Run (Mis. Setelah Retrain `frac50` Selesai)",
        "",
        "```powershell",
        r"C:\Python313\python.exe -m new_train.cross_fraction_analysis",
        "```",
        "",
    ])

    readme_path = out_dir / "README_SUMMARY.md"
    readme_path.write_text("\n".join(lines), encoding="utf-8")
    return readme_path


def write_unified_json(data: dict[str, Any], stat_res: dict[str, Any], out_dir: Path) -> Path:
    # Strip heavy numpy arrays and per-image dicts to keep report compact & fast to read
    clean_evals: dict[str, Any] = {"valid": {}, "test": {}}
    for split in ("valid", "test"):
        for f in data["fractions"]:
            clean_evals[split][str(f)] = {}
            for m in MODE_ORDER:
                ev = data["evals"][split][f][m]
                clean_evals[split][str(f)][m] = {
                    "checkpoint_name": ev["checkpoint_name"],
                    "threshold_source": ev["threshold_source"],
                    "inference_seconds": ev["inference_seconds"],
                    "inference_fps": ev["inference_fps"],
                    "summary": ev["summary"],
                    "coco": ev["coco"],
                }

    payload = {
        "manifest_sha256": data["manifest_sha256"],
        "fractions": data["fractions"],
        "non_rsna_ckpt_fractions": data["non_rsna_ckpt_fractions"],
        "hyperparam_notes": data["hyperparam_notes"],
        "runs": {str(f): data["runs"][f] for f in data["fractions"]},
        "evals": clean_evals,
        "eval_check_regular": {str(k): v for k, v in data["eval_check_regular"].items()},
        "statistics": {
            "pairwise": {
                split: {str(f): stat_res["pairwise"][split][f] for f in data["fractions"]}
                for split in ("valid", "test")
            },
            "scaling": stat_res["scaling"],
        },
    }
    p = out_dir / "cross_fraction_report.json"
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cross-fraction thesis analysis & visualization suite.")
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("outputs/new_train"),
        help="Root directory containing frac25/, frac50/, frac75/, frac100/ folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/new_train/cross_fraction"),
        help="Output directory for figures, tables, and unified JSON report.",
    )
    parser.add_argument(
        "--fractions",
        type=int,
        nargs="+",
        default=list(DEFAULT_FRACTIONS),
        help="Data fractions (percentages) to analyze, in ascending order.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=10000,
        help="Number of paired bootstrap resamples (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for paired bootstrap resampling.",
    )
    args = parser.parse_args(argv)

    fractions = tuple(sorted(set(args.fractions)))
    input_root = args.input_root.resolve()
    out_dir = args.output_dir.resolve()
    figs_dir = out_dir / "figures"
    tables_dir = out_dir / "tables"
    figs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    print(f"[cross_frac] Loading fractions {fractions} from {input_root} ...", flush=True)
    data = load_all_experiments(input_root, fractions)
    print(f"[cross_frac] Manifest SHA-256 verified identical: {data['manifest_sha256'][:16]}...", flush=True)
    if data["non_rsna_ckpt_fractions"]:
        print(f"[cross_frac] Auto-detected non-best_rsna fractions: {data['non_rsna_ckpt_fractions']}", flush=True)
        for note in data["hyperparam_notes"]:
            print(f"             - {note}", flush=True)
    else:
        print("[cross_frac] All fractions use checkpoint_best_rsna.pth (uniform).", flush=True)

    print(f"[cross_frac] Running vectorized paired bootstrap (B={args.n_bootstrap:,}, seed={args.seed}) ...", flush=True)
    stat_res = compute_all_stats(data, n_bootstrap=args.n_bootstrap, seed=args.seed)

    print(f"[cross_frac] Exporting tables to {tables_dir} ...", flush=True)
    table_paths = export_tables(data, stat_res, tables_dir)

    print(f"[cross_frac] Rendering 300-DPI figures to {figs_dir} ...", flush=True)
    fig_jobs = [
        (figs_dir / "01_scaling_curves_test.png", lambda p: plot_scaling_curves(data, "test", p)),
        (figs_dir / "01b_scaling_curves_valid.png", lambda p: plot_scaling_curves(data, "valid", p)),
        (figs_dir / "02_delta_vs_baseline_ci_test.png", lambda p: plot_delta_vs_baseline_ci(data, stat_res, "test", p)),
        (figs_dir / "03_data_scaling_gain_25_to_100_test.png", lambda p: plot_data_scaling_gain(data, stat_res, p)),
        (figs_dir / "04_valid_vs_test_and_peak_ema.png", lambda p: plot_valid_vs_test_and_peak_ema(data, p)),
        (figs_dir / "05_per_iou_localization_test.png", lambda p: plot_per_iou_localization(data, p)),
        (figs_dir / "06_clinical_tradeoff_profile_test.png", lambda p: plot_clinical_tradeoff(data, p)),
        (figs_dir / "07_efficiency_heatmap_test.png", lambda p: plot_efficiency_heatmap(data, p)),
        (figs_dir / "08_training_curves_overlay.png", lambda p: plot_training_curves_overlay(data, p)),
        (figs_dir / "09_threshold_sweep_valid.png", lambda p: plot_threshold_sweep_valid(data, p)),
    ]
    fig_paths: list[Path] = []
    for path, fn in fig_jobs:
        fn(path)
        fig_paths.append(path)
        print(f"  [Fig] {path.name}", flush=True)

    report_path = write_unified_json(data, stat_res, out_dir)
    readme_path = write_readme_summary(data, stat_res, fig_paths, table_paths, out_dir)

    print(f"\n[cross_frac] DONE! Saved {len(fig_paths)} figures, {len(table_paths)} table files, "
          f"{report_path.name}, and {readme_path.name} -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

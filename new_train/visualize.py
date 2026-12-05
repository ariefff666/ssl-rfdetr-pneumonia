"""Thesis comparison, statistical tests, and visualization suite for ``new_train``.

Generates non-redundant, publication-ready comparisons across all available modes
(``baseline``, ``ssl``, ``supervised``) at a given data fraction, plus cross-fraction
data-efficiency curves when multiple fractions have been evaluated:

  1. Dataset sample grid & split composition chart (accurately labeled natural vs balanced).
  2. Training & validation learning curves (Train/Val loss, COCO mAP, RSNA Official, F1@50).
  3. Multi-metric comparison bar chart + Delta-vs-Baseline chart (RSNA Official, RSNA Pos-Only,
     COCO mAP@50:95, mAP@50, mAP@75, mAR@500, F1@50, Specificity).
  4. RSNA per-IoU-threshold curve (0.40 -> 0.75) showing localization tightness per backbone.
  5. Image-level RSNA error profile (Matched Pos, Missed Pos, True Neg, False Pos).
  6. Per-mode qualitative detection cases (TP / FP / FN) & Side-by-Side comparison on the
     same chest X-rays (reuses cached eval predictions when available, avoiding extra GPU runs).
  7. Paired statistical significance tests (Wilcoxon signed-rank, McNemar's test,
     Bootstrap 95% CI) matching Proposal Bab 3.3.4C.
  8. Thesis-ready summary tables (``comparison_table_frac<N>.csv``, ``.md``, ``metrics_frac<N>.json``).
  9. Cross-fraction data efficiency tracker (25% / 50% / 75% / 100%).

Tolerant of partial runs: if only 1 or 2 modes exist, renders per-mode outputs cleanly
without ever fabricating or zero-filling missing modes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

from new_train.rsna_metrics import RSNA_IOU_THRESHOLDS, compute_iou


MODE_ORDER = ("baseline", "ssl", "supervised")
MODE_STYLE: dict[str, dict[str, str]] = {
    "baseline": {
        "label": "Baseline (Original RF-DETR)",
        "short": "Baseline",
        "color": "#F59E0B",
    },
    "ssl": {
        "label": "Continual SSL (CXR P16)",
        "short": "SSL (CXR)",
        "color": "#2563EB",
    },
    "supervised": {
        "label": "Supervised (ImageNet ViT-S/16)",
        "short": "Supervised",
        "color": "#9333EA",
    },
}

GT_COLOR = "#10B981"
FN_COLOR = "#F97316"
TN_COLOR = "#6B7280"
FP_COLOR = "#EF4444"

TABLE_METRIC_SPECS: tuple[tuple[str, str, str], ...] = (
    ("RSNA Official (0.40:0.75)", "rsna_score_official", ".4f"),
    ("RSNA Positive-Only", "rsna_score_pos", ".4f"),
    ("RSNA Legacy (TN=1)", "rsna_score_all_tn1", ".4f"),
    ("COCO mAP@50:95", "coco_map_50_95", ".4f"),
    ("COCO mAP@50", "coco_map_50", ".4f"),
    ("COCO mAP@75", "coco_map_75", ".4f"),
    ("COCO mAR@100", "coco_mar_100", ".4f"),
    ("COCO mAR@500", "coco_mar_500", ".4f"),
    ("F1@50", "f1_50", ".4f"),
    ("Precision@50", "precision_50", ".4f"),
    ("Recall@50", "recall_50", ".4f"),
    ("Specificity (Neg)", "specificity", ".4f"),
    ("Neg FP Rate", "neg_fp_rate", ".4f"),
    ("Opt Conf Threshold", "conf_threshold", ".2f"),
)


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _find_metrics_csv(run_dir: Path | None) -> Path | None:
    if run_dir is None or not run_dir.is_dir():
        return None
    direct = run_dir / "metrics.csv"
    if direct.is_file():
        return direct
    for pattern in ("**/metrics.csv", "lightning_logs/**/metrics.csv"):
        matches = sorted(run_dir.glob(pattern))
        if matches:
            return matches[-1]
    return None


def extract_mode_metrics(eval_json: dict[str, Any] | None, run_dir: Path | None) -> dict[str, Any] | None:
    """Extract normalized scalar metrics from standalone evaluation JSON (preferred) or metrics.csv."""
    out: dict[str, Any] = {}

    if eval_json:
        summary = eval_json.get("summary") or {}
        coco = eval_json.get("coco") or {}
        out.update(
            {
                "metric_source": f"standalone_eval:{eval_json.get('split', 'valid')}",
                "rsna_score_official": summary.get("rsna_score_official"),
                "rsna_score_pos": summary.get("rsna_score_pos"),
                "rsna_score_all_tn1": summary.get("rsna_score_all_tn1"),
                "neg_fp_rate": summary.get("neg_fp_rate"),
                "specificity": summary.get("specificity"),
                "image_sensitivity": summary.get("image_sensitivity"),
                "precision_50": summary.get("precision_50"),
                "recall_50": summary.get("recall_50"),
                "f1_50": summary.get("f1_50"),
                "conf_threshold": summary.get("conf_threshold"),
                "per_iou_official": summary.get("per_iou_official"),
                "coco_map_50_95": coco.get("map_50_95"),
                "coco_map_50": coco.get("map_50"),
                "coco_map_75": coco.get("map_75"),
                "coco_mar_100": coco.get("mar_100"),
                "coco_mar_500": coco.get("mar_500"),
            }
        )
        return out

    csv_path = _find_metrics_csv(run_dir)
    if csv_path is None:
        return None

    best_row: dict[str, Any] | None = None
    best_score = -1.0
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                score_raw = (
                    row.get("val/rsna_mAP_official")
                    or row.get("val/ema_mAP_50_95")
                    or row.get("val/mAP_50_95")
                )
                if not score_raw:
                    continue
                try:
                    score = float(score_raw)
                except ValueError:
                    continue
                if score >= best_score:
                    best_score = score
                    best_row = row
    except Exception:
        return None

    if not best_row:
        return None

    def _f(key: str, fallback_key: str | None = None) -> float | None:
        raw = best_row.get(key)
        if (raw is None or raw == "") and fallback_key:
            raw = best_row.get(fallback_key)
        if raw is None or raw == "":
            return None
        try:
            v = float(raw)
            return v if math.isfinite(v) else None
        except ValueError:
            return None

    neg_fp = _f("val/rsna_neg_fp_rate")
    return {
        "metric_source": "training_csv",
        "rsna_score_official": _f("val/rsna_mAP_official"),
        "rsna_score_pos": _f("val/rsna_mAP_pos"),
        "rsna_score_all_tn1": _f("val/rsna_mAP_all_tn1"),
        "neg_fp_rate": neg_fp,
        "specificity": (1.0 - neg_fp) if neg_fp is not None else None,
        "precision_50": _f("val/rsna_precision_50", "val/ema_precision"),
        "recall_50": _f("val/rsna_recall_50", "val/ema_recall"),
        "f1_50": _f("val/rsna_f1_50", "val/ema_F1"),
        "conf_threshold": _f("val/rsna_best_conf"),
        "coco_map_50_95": _f("val/ema_mAP_50_95", "val/mAP_50_95"),
        "coco_map_50": _f("val/ema_mAP_50", "val/mAP_50"),
        "coco_map_75": _f("val/ema_mAP_75", "val/mAP_75"),
        "coco_mar_100": None,
        "coco_mar_500": _f("val/ema_mAR", "val/mAR"),
    }


def build_comparison_rows(modes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build structured rows for CSV / Markdown / console comparison tables."""
    rows: list[dict[str, Any]] = []
    for label, key, fmt in TABLE_METRIC_SPECS:
        row: dict[str, Any] = {"metric": label, "key": key, "fmt": fmt}
        for mode in modes:
            metrics = mode.get("metrics") or {}
            row[mode["key"]] = metrics.get(key)
        rows.append(row)
    return rows


def format_comparison_markdown(modes: list[dict[str, Any]], fraction: int, split: str) -> str:
    """Format a thesis-ready Markdown comparison table."""
    active = [m for m in modes if m.get("metrics")]
    if not active:
        return f"# RF-DETR Comparison — Fraction {fraction}% ({split})\n\nNo metrics available yet.\n"

    rows = build_comparison_rows(active)
    headers = ["Metric"] + [m["short"] for m in active]
    # Add delta columns vs baseline if baseline + another mode exist
    has_base = any(m["key"] == "baseline" for m in active)
    delta_modes = [m for m in active if m["key"] != "baseline"] if has_base else []
    for dm in delta_modes:
        headers.append(f"Δ ({dm['short']} - Base)")

    lines = [
        f"# RF-DETR Research Comparison — Fraction {fraction}% ({split})",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    for row in rows:
        fmt = row["fmt"]
        cells = [row["metric"]]
        base_val = row.get("baseline")
        for m in active:
            val = row.get(m["key"])
            cells.append(format(val, fmt) if isinstance(val, (int, float)) else "N/A")
        for dm in delta_modes:
            val = row.get(dm["key"])
            if isinstance(val, (int, float)) and isinstance(base_val, (int, float)):
                diff = val - base_val
                cells.append(f"{diff:+{fmt}}")
            else:
                cells.append("N/A")
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def save_comparison_tables(modes: list[dict[str, Any]], fraction: int, split: str, output_dir: Path) -> None:
    """Write metrics JSON, CSV, and Markdown comparison tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    active = [m for m in modes if m.get("metrics")]

    # 1. Machine-readable JSON (used by cross-fraction tracker; split-scoped so valid & test never collide)
    json_payload = {
        "fraction": int(fraction),
        "split": split,
        "models": {m["key"]: m["metrics"] for m in active},
    }
    json_path = output_dir / f"metrics_frac{fraction}_{split}.json"
    json_path.write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")

    # 2. CSV table
    rows = build_comparison_rows(active)
    csv_path = output_dir / f"comparison_table_frac{fraction}_{split}.csv"
    fieldnames = ["metric"] + [m["key"] for m in active]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out_row = {"metric": row["metric"]}
            for m in active:
                val = row.get(m["key"])
                out_row[m["key"]] = f"{val:.6f}" if isinstance(val, (int, float)) else ""
            writer.writerow(out_row)

    # 3. Markdown table
    md_text = format_comparison_markdown(active, fraction, split)
    md_path = output_dir / f"comparison_table_frac{fraction}_{split}.md"
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text, flush=True)
    print(f"  [Viz] Saved tables: {json_path.name}, {csv_path.name}, {md_path.name}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Paired Statistical Tests (Proposal Bab 3.3.4C — pure-Python + scipy optional)
# ─────────────────────────────────────────────────────────────────────────────

def compute_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap confidence interval for mean(A) - mean(B)."""
    n = len(scores_a)
    if n == 0:
        return {"test": "Bootstrap CI", "error": "empty input"}

    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    observed = sum(diffs) / n
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_bootstrap):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        boot_means.append(sample_sum / n)
    boot_means.sort()

    alpha = 1.0 - ci_level
    lo_idx = max(0, min(n_bootstrap - 1, int(math.floor(n_bootstrap * alpha / 2.0))))
    hi_idx = max(0, min(n_bootstrap - 1, int(math.ceil(n_bootstrap * (1.0 - alpha / 2.0))) - 1))
    ci_lo = float(boot_means[lo_idx])
    ci_hi = float(boot_means[hi_idx])
    return {
        "test": "Bootstrap CI",
        "observed_diff": float(observed),
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
        "ci_level": float(ci_level),
        "significant": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "n_bootstrap": int(n_bootstrap),
        "mean_a": float(sum(scores_a) / n),
        "mean_b": float(sum(scores_b) / n),
    }


def compute_mcnemar(correct_a: list[bool], correct_b: list[bool]) -> dict[str, Any]:
    """McNemar's test with continuity correction for paired detection agreement."""
    n11 = sum(1 for a, b in zip(correct_a, correct_b) if a and b)
    n00 = sum(1 for a, b in zip(correct_a, correct_b) if not a and not b)
    n10 = sum(1 for a, b in zip(correct_a, correct_b) if a and not b)
    n01 = sum(1 for a, b in zip(correct_a, correct_b) if not a and b)

    contingency = {
        "both_right": n11,
        "both_wrong": n00,
        "a_right_b_wrong": n10,
        "a_wrong_b_right": n01,
    }
    if (n01 + n10) == 0:
        return {
            "test": "McNemar",
            "statistic": 0.0,
            "p_value": 1.0,
            "significant_005": False,
            "contingency": contingency,
            "n_images": len(correct_a),
        }

    chi2_stat = ((abs(n01 - n10) - 1.0) ** 2) / (n01 + n10)
    # Survival function of chi2(df=1) equals erfc(sqrt(x / 2)) — exact without scipy!
    p_value = math.erfc(math.sqrt(max(0.0, chi2_stat) / 2.0))
    return {
        "test": "McNemar",
        "statistic": float(chi2_stat),
        "p_value": float(p_value),
        "significant_005": bool(p_value < 0.05),
        "contingency": contingency,
        "n_images": len(correct_a),
    }


def compute_wilcoxon(scores_a: list[float], scores_b: list[float]) -> dict[str, Any]:
    """Wilcoxon signed-rank test (uses scipy when available)."""
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    if len(nonzero) < 10:
        return {
            "test": "Wilcoxon Signed-Rank",
            "statistic": None,
            "p_value": None,
            "significant_005": None,
            "n_pairs": len(scores_a),
            "n_nonzero_diffs": len(nonzero),
            "note": f"Too few non-zero paired differences ({len(nonzero)} < 10)",
        }
    try:
        from scipy.stats import wilcoxon

        stat, p_val = wilcoxon(nonzero)
        return {
            "test": "Wilcoxon Signed-Rank",
            "statistic": float(stat),
            "p_value": float(p_val),
            "significant_005": bool(p_val < 0.05),
            "significant_001": bool(p_val < 0.01),
            "n_pairs": len(scores_a),
            "n_nonzero_diffs": len(nonzero),
            "mean_diff": float(sum(diffs) / len(diffs)),
        }
    except ImportError:
        return {
            "test": "Wilcoxon Signed-Rank",
            "statistic": None,
            "p_value": None,
            "significant_005": None,
            "n_pairs": len(scores_a),
            "n_nonzero_diffs": len(nonzero),
            "note": "scipy not installed",
        }


def run_paired_statistical_tests(
    modes: list[dict[str, Any]],
    fraction: int,
    split: str,
    output_dir: Path,
) -> dict[str, Any] | None:
    """Run Wilcoxon, McNemar, and Bootstrap 95% CI for every available mode pair."""
    eval_modes = [m for m in modes if (m.get("eval_json") or {}).get("per_image")]
    if len(eval_modes) < 2:
        print("  [Skip] Need standalone eval JSONs for >= 2 modes to run statistical tests", flush=True)
        return None

    pairs_to_test = [
        ("ssl", "baseline"),
        ("supervised", "baseline"),
        ("ssl", "supervised"),
    ]
    by_key = {m["key"]: m for m in eval_modes}
    results: dict[str, Any] = {"fraction": int(fraction), "split": split, "comparisons": {}}

    for key_a, key_b in pairs_to_test:
        if key_a not in by_key or key_b not in by_key:
            continue
        pi_a = by_key[key_a]["eval_json"]["per_image"]
        pi_b = by_key[key_b]["eval_json"]["per_image"]
        common_ids = sorted(set(pi_a.keys()) & set(pi_b.keys()))
        if not common_ids:
            continue

        # Positive images (where official RSNA score is always defined for both models)
        pos_ids = [i for i in common_ids if pi_a[i].get("has_gt") and pi_b[i].get("has_gt")]
        pos_a = [float(pi_a[i]["rsna_score"] or 0.0) for i in pos_ids]
        pos_b = [float(pi_b[i]["rsna_score"] or 0.0) for i in pos_ids]

        # All-image decision agreement (McNemar) & TN=1 score
        corr_a = [bool(pi_a[i].get("detected_correctly", False)) for i in common_ids]
        corr_b = [bool(pi_b[i].get("detected_correctly", False)) for i in common_ids]

        comp_key = f"{key_a}_vs_{key_b}"
        results["comparisons"][comp_key] = {
            "n_common_images": len(common_ids),
            "n_positive_images": len(pos_ids),
            "positive_wilcoxon": compute_wilcoxon(pos_a, pos_b),
            "positive_bootstrap_ci": compute_bootstrap_ci(pos_a, pos_b),
            "all_images_mcnemar": compute_mcnemar(corr_a, corr_b),
        }

    if not results["comparisons"]:
        return None

    out_path = output_dir / f"statistical_tests_frac{fraction}_{split}.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"  [Viz] Saved statistical tests: {out_path.name}", flush=True)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Plotting Suite (Matplotlib lazily imported so pure tests run without it)
# ─────────────────────────────────────────────────────────────────────────────

def _configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#0F172A",
            "text.color": "#0F172A",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "grid.color": "#E2E8F0",
            "font.family": "sans-serif",
            "font.size": 10.5,
        }
    )
    return plt


def _draw_boxes(ax, img, gts, preds, pred_color: str) -> None:
    import matplotlib.patches as patches

    ax.imshow(img, cmap="gray")
    for gt in gts:
        x1, y1, x2, y2 = gt
        ax.add_patch(
            patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2.0, edgecolor=GT_COLOR, facecolor="none", linestyle="--",
            )
        )
    for pred in preds:
        x1, y1, x2, y2, conf = pred
        ax.add_patch(
            patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2.0, edgecolor=pred_color, facecolor="none",
            )
        )
        ax.text(
            x1, max(4, y1 - 6), f"{conf:.2f}",
            fontsize=8, color="#FFFFFF", fontweight="bold",
            bbox=dict(facecolor=pred_color, alpha=0.82, pad=1.5, edgecolor="none"),
        )
    ax.axis("off")


def plot_data_distribution(dataset_dir: Path, fraction: int, output_dir: Path) -> None:
    plt = _configure_matplotlib()
    import numpy as np

    summary = _load_json(dataset_dir / "dataset_summary.json") or {}
    dist_tag = "Balanced Train 1:1" if summary.get("balanced") else "Natural Distribution"
    splits = ("train", "valid", "test")
    pos_counts, neg_counts = [], []
    for sp in splits:
        coco = _load_json(dataset_dir / sp / "_annotations.coco.json")
        if not coco:
            pos_counts.append(0)
            neg_counts.append(0)
            continue
        pos_ids = {ann["image_id"] for ann in coco.get("annotations", [])}
        pos_counts.append(len(pos_ids))
        neg_counts.append(len(coco.get("images", [])) - len(pos_ids))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    fig.suptitle(f"RSNA Dataset Composition — Fraction {fraction}% ({dist_tag})", fontsize=13.5, fontweight="bold")

    x = np.arange(len(splits))
    axes[0].bar(x, pos_counts, color="#EF4444", label="Positive (Lung Opacity)")
    axes[0].bar(x, neg_counts, bottom=pos_counts, color="#10B981", label="Negative (No Opacity)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.capitalize() for s in splits])
    axes[0].set_ylabel("Images")
    axes[0].set_title("Per-Split Class Counts")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.5)
    for i, (p, n) in enumerate(zip(pos_counts, neg_counts)):
        tot = p + n
        if tot > 0:
            axes[0].text(i, tot + max(pos_counts + neg_counts) * 0.02, f"{tot}\n({100*p/tot:.1f}% pos)", ha="center", va="bottom", fontsize=9)

    tot_p, tot_n = sum(pos_counts), sum(neg_counts)
    if tot_p + tot_n > 0:
        axes[1].pie(
            [tot_p, tot_n],
            labels=[f"Positive\n{tot_p}", f"Negative\n{tot_n}"],
            colors=["#EF4444", "#10B981"],
            autopct="%1.1f%%",
            startangle=90,
        )
        axes[1].set_title("Overall Dataset Ratio")

    plt.tight_layout()
    save_path = output_dir / f"data_distribution_frac{fraction}.png"
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Viz] Saved: {save_path.name}", flush=True)


def _read_csv_series(csv_path: Path, key: str, fallback_key: str | None = None) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as stream:
            for idx, row in enumerate(csv.DictReader(stream)):
                raw = row.get(key)
                if (raw is None or raw == "") and fallback_key:
                    raw = row.get(fallback_key)
                if raw is None or raw == "":
                    continue
                try:
                    y = float(raw)
                    x = float(row.get("epoch", idx))
                except ValueError:
                    continue
                if math.isfinite(y):
                    xs.append(x)
                    ys.append(y)
    except Exception:
        pass
    return xs, ys


def plot_training_curves(modes: list[dict[str, Any]], fraction: int, output_dir: Path) -> None:
    plt = _configure_matplotlib()

    panels = [
        ("Training & Validation Loss", "train/loss", "val/loss"),
        ("COCO Validation mAP@50:95", "val/ema_mAP_50_95", "val/mAP_50_95"),
        ("Official RSNA mAP@[0.40:0.75]", "val/rsna_mAP_official", None),
        ("Validation F1@50", "val/rsna_f1_50", "val/ema_F1"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    axes = axes.flatten()
    fig.suptitle(f"Training Dynamics — Fraction {fraction}%", fontsize=14, fontweight="bold")

    plotted = False
    for mode in modes:
        csv_path = _find_metrics_csv(mode.get("dir"))
        if csv_path is None:
            continue
        color = mode["color"]
        short = mode["short"]

        # Panel 0: train loss (solid) + val loss (dashed)
        tx, ty = _read_csv_series(csv_path, "train/loss")
        vx, vy = _read_csv_series(csv_path, "val/loss")
        if ty:
            axes[0].plot(tx, ty, color=color, linewidth=2.0, label=f"{short} (train)")
            plotted = True
        if vy:
            axes[0].plot(vx, vy, color=color, linewidth=1.6, linestyle="--", alpha=0.8, label=f"{short} (val)")
            plotted = True

        # Panels 1..3
        for ax, (_, k1, k2) in zip(axes[1:], panels[1:]):
            xs, ys = _read_csv_series(csv_path, k1, k2)
            if ys:
                ax.plot(xs, ys, color=color, linewidth=2.2, marker="o", markersize=3.5, label=short)
                plotted = True

    if not plotted:
        plt.close(fig)
        print("  [Skip] No metrics.csv training curves found", flush=True)
        return

    for ax, (title, _, _) in zip(axes, panels):
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.6)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8.5)

    plt.tight_layout()
    save_path = output_dir / f"training_curves_frac{fraction}.png"
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Viz] Saved: {save_path.name}", flush=True)


def plot_metric_comparison(modes: list[dict[str, Any]], fraction: int, split: str, output_dir: Path) -> None:
    plt = _configure_matplotlib()
    import numpy as np

    active = [m for m in modes if m.get("metrics")]
    if not active:
        print("  [Skip] No metrics available for comparison chart", flush=True)
        return

    specs = [
        ("RSNA Official", "rsna_score_official"),
        ("RSNA Pos-Only", "rsna_score_pos"),
        ("COCO mAP@50:95", "coco_map_50_95"),
        ("COCO mAP@50", "coco_map_50"),
        ("COCO mAP@75", "coco_map_75"),
        ("COCO mAR@500", "coco_mar_500"),
        ("F1@50", "f1_50"),
        ("Specificity", "specificity"),
    ]
    # Keep only metrics where at least one mode has a numeric value
    specs = [
        (lbl, key)
        for lbl, key in specs
        if any(isinstance(m["metrics"].get(key), (int, float)) for m in active)
    ]
    if not specs:
        return

    has_base = any(m["key"] == "baseline" for m in active)
    other_modes = [m for m in active if m["key"] != "baseline"] if has_base else []
    n_rows = 2 if (has_base and other_modes) else 1

    fig, axes = plt.subplots(n_rows, 1, figsize=(13.0, 5.2 * n_rows))
    if n_rows == 1:
        axes = [axes]

    x = np.arange(len(specs))
    width = 0.72 / max(len(active), 1)

    ax = axes[0]
    for idx, m in enumerate(active):
        offset = (idx - (len(active) - 1) / 2.0) * width
        vals = [
            float(m["metrics"][k]) if isinstance(m["metrics"].get(k), (int, float)) else np.nan
            for _, k in specs
        ]
        bars = ax.bar(x + offset, [0.0 if np.isnan(v) else v for v in vals], width=width, color=m["color"], label=m["label"], alpha=0.92)
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.015,
                    f"{val:.3f}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold", rotation=0,
                )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in specs], rotation=18, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(f"Detection Performance Comparison — Fraction {fraction}% ({split})", fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.6)

    if n_rows == 2:
        ax_d = axes[1]
        base_metrics = next(m["metrics"] for m in active if m["key"] == "baseline")
        d_width = 0.65 / max(len(other_modes), 1)
        for idx, m in enumerate(other_modes):
            offset = (idx - (len(other_modes) - 1) / 2.0) * d_width
            deltas = []
            for _, k in specs:
                v = m["metrics"].get(k)
                b = base_metrics.get(k)
                deltas.append((float(v) - float(b)) if isinstance(v, (int, float)) and isinstance(b, (int, float)) else np.nan)
            bars = ax_d.bar(
                x + offset,
                [0.0 if np.isnan(v) else v for v in deltas],
                width=d_width,
                color=m["color"],
                label=f"{m['short']} − Baseline",
                alpha=0.9,
            )
            for bar, d in zip(bars, deltas):
                if not np.isnan(d):
                    va = "bottom" if d >= 0 else "top"
                    y_pos = d + 0.004 if d >= 0 else d - 0.004
                    ax_d.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{d:+.3f}", ha="center", va=va, fontsize=8, fontweight="bold")
        ax_d.axhline(0.0, color="#334155", linewidth=1.0)
        ax_d.set_xticks(x)
        ax_d.set_xticklabels([lbl for lbl, _ in specs], rotation=18, ha="right")
        ax_d.set_ylabel("Δ vs Baseline")
        ax_d.set_title("Relative Gain / Drop Compared to Baseline Original RF-DETR", fontweight="bold")
        ax_d.legend()
        ax_d.grid(axis="y", alpha=0.6)

    plt.tight_layout()
    save_path = output_dir / f"metrics_comparison_frac{fraction}_{split}.png"
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Viz] Saved: {save_path.name}", flush=True)


def plot_rsna_iou_curve(modes: list[dict[str, Any]], fraction: int, split: str, output_dir: Path) -> None:
    """Plot RSNA precision across each IoU threshold (0.40 -> 0.75) to inspect localization tightness."""
    plt = _configure_matplotlib()

    curves = []
    for m in modes:
        per_iou = (m.get("metrics") or {}).get("per_iou_official")
        if isinstance(per_iou, dict) and per_iou:
            xs = [float(t) for t in RSNA_IOU_THRESHOLDS if f"{t:.2f}" in per_iou]
            ys = [float(per_iou[f"{t:.2f}"]) for t in xs]
            if xs:
                curves.append((m, xs, ys))
    if not curves:
        print("  [Skip] Per-IoU RSNA breakdown not available", flush=True)
        return

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for m, xs, ys in curves:
        ax.plot(xs, ys, "o-", linewidth=2.3, markersize=6, color=m["color"], label=m["label"])
        for x_val, y_val in zip(xs, ys):
            ax.annotate(f"{y_val:.3f}", (x_val, y_val), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color=m["color"])

    ax.set_xticks(list(RSNA_IOU_THRESHOLDS))
    ax.set_xlabel("IoU Threshold")
    ax.set_ylabel("RSNA Precision  TP / (TP + FP + FN)")
    ax.set_title(f"RSNA Localization Curve Across IoU Thresholds — Fraction {fraction}% ({split})", fontweight="bold")
    ax.grid(True, alpha=0.6)
    ax.legend()

    plt.tight_layout()
    save_path = output_dir / f"rsna_iou_curve_frac{fraction}_{split}.png"
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Viz] Saved: {save_path.name}", flush=True)


def plot_error_profile(modes: list[dict[str, Any]], fraction: int, split: str, output_dir: Path) -> None:
    plt = _configure_matplotlib()
    import numpy as np

    rows = []
    for m in modes:
        summary = (m.get("eval_json") or {}).get("summary")
        if not summary or "num_pos_matched_images" not in summary:
            continue
        rows.append(
            (
                m,
                {
                    "Matched Positive": int(summary["num_pos_matched_images"]),
                    "Missed Positive": int(summary["num_pos_missed_images"]),
                    "True Negative": int(summary["num_neg_tn_images"]),
                    "False Positive (on Neg)": int(summary["num_neg_fp_images"]),
                },
            )
        )
    if not rows:
        print("  [Skip] Image-level RSNA error profile not available", flush=True)
        return

    labels = [m["short"] for m, _ in rows]
    keys = ["Matched Positive", "Missed Positive", "True Negative", "False Positive (on Neg)"]
    colors = [GT_COLOR, FN_COLOR, TN_COLOR, FP_COLOR]
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for k, col in zip(keys, colors):
        vals = np.array([counts[k] for _, counts in rows])
        ax.bar(x, vals, bottom=bottom, label=k, color=col, width=0.52)
        for i, v in enumerate(vals):
            if v > 0:
                ax.text(i, bottom[i] + v / 2.0, str(v), ha="center", va="center", fontsize=9, fontweight="bold", color="#FFFFFF")
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of Images")
    ax.set_title(f"Image-Level RSNA Error Profile — Fraction {fraction}% ({split})", fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.5)

    plt.tight_layout()
    save_path = output_dir / f"rsna_error_profile_frac{fraction}_{split}.png"
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Viz] Saved: {save_path.name}", flush=True)


def _get_predictions_for_viz(
    mode: dict[str, Any],
    dataset_dir: Path,
    split: str,
    coco: dict[str, Any],
    image_subset: list[dict[str, Any]],
    threshold: float,
) -> dict[int, list[list[float]]] | None:
    """Use cached predictions from eval JSON if present; else run targeted inference on subset."""
    cached = (mode.get("eval_json") or {}).get("predictions")
    if isinstance(cached, dict) and cached:
        out: dict[int, list[list[float]]] = {}
        for img_info in image_subset:
            iid = int(img_info["id"])
            raw = cached.get(str(iid), [])
            out[iid] = [p for p in raw if float(p[4]) >= threshold]
        return out

    model_dir = mode.get("dir")
    if model_dir is None:
        return None
    try:
        from PIL import Image
        from new_train.evaluate import find_checkpoint, load_rfdetr_for_inference

        ckpt = find_checkpoint(model_dir)
        model, _ = load_rfdetr_for_inference(ckpt)
    except Exception as exc:
        print(f"  [Skip] Cannot load checkpoint for {mode['short']}: {exc}", flush=True)
        return None

    out = {}
    for img_info in image_subset:
        iid = int(img_info["id"])
        img_path = dataset_dir / split / img_info["file_name"]
        if not img_path.is_file():
            continue
        with Image.open(img_path) as im:
            dets = model.predict(im.convert("RGB"), threshold=threshold)
        preds: list[list[float]] = []
        if hasattr(dets, "xyxy") and dets.xyxy is not None and len(dets.xyxy) > 0:
            for box, conf in zip(dets.xyxy, dets.confidence):
                vals = box.tolist() if hasattr(box, "tolist") else list(box)
                s = conf.item() if hasattr(conf, "item") else float(conf)
                preds.append([float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]), float(s)])
        out[iid] = preds
    return out


def plot_qualitative_examples(
    dataset_dir: Path,
    split: str,
    modes: list[dict[str, Any]],
    output_dir: Path,
    default_threshold: float = 0.30,
    max_side_by_side: int = 5,
) -> None:
    """Render side-by-side comparison and per-mode TP/FP/FN detection grids."""
    plt = _configure_matplotlib()
    import matplotlib.patches as patches
    import numpy as np
    from PIL import Image

    coco = _load_json(dataset_dir / split / "_annotations.coco.json")
    if not coco:
        return

    gt_map: dict[int, list[list[float]]] = {}
    for ann in coco.get("annotations", []):
        x, y, w, h = ann["bbox"]
        gt_map.setdefault(int(ann["image_id"]), []).append([float(x), float(y), float(x + w), float(y + h)])

    pos_imgs = [img for img in coco["images"] if int(img["id"]) in gt_map]
    neg_imgs = [img for img in coco["images"] if int(img["id"]) not in gt_map]
    scan_subset = pos_imgs[:60] + neg_imgs[:40]
    if not scan_subset:
        return

    preds_by_mode: dict[str, tuple[dict[str, Any], dict[int, list[list[float]]], float]] = {}
    for m in modes:
        thr = float((m.get("metrics") or {}).get("conf_threshold") or default_threshold)
        preds = _get_predictions_for_viz(m, dataset_dir, split, coco, scan_subset, threshold=thr)
        if preds is not None:
            preds_by_mode[m["key"]] = (m, preds, thr)

    if not preds_by_mode:
        print("  [Skip] No model checkpoints or cached predictions available for qualitative plots", flush=True)
        return

    # 1. Per-mode TP / FP / FN grid
    for key, (m, pred_map, thr) in preds_by_mode.items():
        buckets: dict[str, list[tuple[dict[str, Any], list[list[float]], list[list[float]]]]] = {
            "Matched Positive (TP)": [],
            "False Positive on Neg (FP)": [],
            "Missed Positive (FN)": [],
        }
        for img_info in scan_subset:
            iid = int(img_info["id"])
            gts = gt_map.get(iid, [])
            preds = pred_map.get(iid, [])
            if gts and preds and any(compute_iou(p[:4], g) >= 0.40 for p in preds for g in gts):
                case = "Matched Positive (TP)"
            elif not gts and preds:
                case = "False Positive on Neg (FP)"
            elif gts:
                case = "Missed Positive (FN)"
            else:
                continue
            if len(buckets[case]) < 3:
                buckets[case].append((img_info, gts, preds))
            if all(len(v) >= 3 for v in buckets.values()):
                break

        rows = [(name, items) for name, items in buckets.items() if items]
        if not rows:
            continue
        n_rows = len(rows)
        n_cols = max(len(items) for _, items in rows)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 4.4 * n_rows))
        axes = np.array(axes, dtype=object).reshape(n_rows, n_cols)
        fig.suptitle(f"Detection Cases — {m['label']} (conf={thr:.2f}, {split})", fontsize=13.5, fontweight="bold")

        for r_idx, (case_name, items) in enumerate(rows):
            for c_idx in range(n_cols):
                ax = axes[r_idx][c_idx]
                if c_idx >= len(items):
                    ax.axis("off")
                    continue
                img_info, gts, preds = items[c_idx]
                img_path = dataset_dir / split / img_info["file_name"]
                with Image.open(img_path) as im:
                    _draw_boxes(ax, im.convert("RGB"), gts, preds, m["color"])
                if c_idx == 0:
                    ax.set_title(case_name, fontsize=10, fontweight="bold", loc="left")

        legend = [
            patches.Patch(edgecolor=GT_COLOR, facecolor="none", linestyle="--", linewidth=2, label="Ground Truth"),
            patches.Patch(edgecolor=m["color"], facecolor="none", linewidth=2, label=f"{m['short']} Prediction"),
        ]
        fig.legend(handles=legend, loc="lower center", ncol=2)
        plt.tight_layout(rect=[0, 0.04, 1, 0.96])
        save_path = output_dir / f"detections_{key}_{split}.png"
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"  [Viz] Saved: {save_path.name}", flush=True)

    # 2. Side-by-side multi-mode comparison on identical positive chest X-rays
    if len(preds_by_mode) >= 2 and pos_imgs:
        chosen = pos_imgs[:max_side_by_side]
        ordered_loaded = [preds_by_mode[k] for k in MODE_ORDER if k in preds_by_mode]
        n_cols = 1 + len(ordered_loaded)
        fig, axes = plt.subplots(len(chosen), n_cols, figsize=(4.2 * n_cols, 4.2 * len(chosen)))
        axes = np.array(axes, dtype=object).reshape(len(chosen), n_cols)
        fig.suptitle(f"Side-by-Side Detection Comparison ({split})", fontsize=14, fontweight="bold")

        axes[0][0].set_title("Ground Truth", fontsize=11.5, fontweight="bold", color=GT_COLOR)
        for c_idx, (m, _, thr) in enumerate(ordered_loaded, start=1):
            axes[0][c_idx].set_title(f"{m['short']} (conf={thr:.2f})", fontsize=11.5, fontweight="bold", color=m["color"])

        for r_idx, img_info in enumerate(chosen):
            iid = int(img_info["id"])
            gts = gt_map.get(iid, [])
            img_path = dataset_dir / split / img_info["file_name"]
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
            _draw_boxes(axes[r_idx][0], rgb, gts, [], GT_COLOR)
            for c_idx, (m, pred_map, _) in enumerate(ordered_loaded, start=1):
                _draw_boxes(axes[r_idx][c_idx], rgb, gts, pred_map.get(iid, []), m["color"])

        plt.tight_layout()
        save_path = output_dir / f"side_by_side_comparison_{split}.png"
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"  [Viz] Saved: {save_path.name}", flush=True)


def plot_cross_fraction_efficiency(output_dir: Path, split: str = "valid") -> None:
    """Plot cross-fraction data-efficiency curve across all frac* sibling folders for ``split``."""
    plt = _configure_matplotlib()
    import numpy as np

    base = output_dir.parent
    records: list[dict[str, Any]] = []
    for frac_dir in sorted(base.glob("frac*")):
        candidates = sorted(frac_dir.glob(f"metrics_frac*_{split}.json"))
        if not candidates:
            # Backward-compatible fallback for older non-split-scoped metrics_frac*.json files
            candidates = [
                p for p in sorted(frac_dir.glob("metrics_frac*.json"))
                if not p.name.endswith("_valid.json") and not p.name.endswith("_test.json")
            ]
        for jf in candidates:
            data = _load_json(jf)
            if data and isinstance(data.get("models"), dict) and data.get("split", split) == split:
                records.append(data)
                break

    if len(records) < 2:
        print(f"  [Skip] Need >= 2 evaluated fractions ({split}) for cross-fraction efficiency curve", flush=True)
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    fig.suptitle(f"Data Efficiency Across Training Fractions (25% -> 100%, {split})", fontsize=14, fontweight="bold")
    specs = [
        ("rsna_score_official", "RSNA Official mAP@[0.40:0.75]"),
        ("coco_map_50_95", "COCO mAP@50:95"),
    ]

    plotted = False
    for ax, (metric_key, ylabel) in zip(axes, specs):
        for mode_key in MODE_ORDER:
            style = MODE_STYLE[mode_key]
            xs, ys = [], []
            for rec in records:
                val = (rec.get("models", {}).get(mode_key) or {}).get(metric_key)
                if isinstance(val, (int, float)):
                    xs.append(int(rec.get("fraction", 0)))
                    ys.append(float(val))
            if len(xs) >= 2:
                order = np.argsort(xs)
                xs_s = [xs[i] for i in order]
                ys_s = [ys[i] for i in order]
                ax.plot(xs_s, ys_s, "o-", linewidth=2.5, markersize=7, color=style["color"], label=style["label"])
                for xv, yv in zip(xs_s, ys_s):
                    ax.annotate(f"{yv:.3f}", (xv, yv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color=style["color"])
                plotted = True
        ax.set_xlabel("Training Data Fraction (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontweight="bold")
        ax.set_xticks([25, 50, 75, 100])
        ax.grid(True, alpha=0.6)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend()

    if not plotted:
        plt.close(fig)
        return

    plt.tight_layout()
    save_path = base / f"cross_fraction_efficiency_{split}.png"
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Viz] Saved: {save_path}", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RF-DETR thesis comparison & visualization suite")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Prepared COCO dataset directory")
    parser.add_argument("--baseline-dir", type=Path, default=None, help="Baseline run checkpoint directory")
    parser.add_argument("--ssl-dir", type=Path, default=None, help="SSL run checkpoint directory")
    parser.add_argument("--supervised-dir", type=Path, default=None, help="Supervised run checkpoint directory")
    parser.add_argument("--eval-dir", type=Path, default=None, help="Directory containing rsna_<mode>_<split>.json reports")
    parser.add_argument("--split", type=str, choices=("valid", "test"), default="valid", help="Evaluation split to compare")
    parser.add_argument("--fraction", type=int, required=True, help="Training fraction percentage (e.g. 25, 50, 75, 100)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write plots and tables")
    parser.add_argument("--threshold", type=float, default=0.30, help="Fallback confidence threshold for qualitative plots")
    parser.add_argument("--skip-qualitative", action="store_true", help="Skip image-level box rendering (faster)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dir_map = {
        "baseline": args.baseline_dir,
        "ssl": args.ssl_dir,
        "supervised": args.supervised_dir,
    }

    modes: list[dict[str, Any]] = []
    for key in MODE_ORDER:
        run_dir = dir_map[key]
        eval_path = (args.eval_dir / f"rsna_{key}_{args.split}.json") if args.eval_dir else None
        eval_json = _load_json(eval_path)
        metrics = extract_mode_metrics(eval_json, run_dir)
        if (run_dir and run_dir.is_dir()) or metrics is not None:
            entry = dict(MODE_STYLE[key])
            entry["key"] = key
            entry["dir"] = run_dir if (run_dir and run_dir.is_dir()) else None
            entry["eval_json"] = eval_json
            entry["metrics"] = metrics
            modes.append(entry)

    print("=" * 74, flush=True)
    print(f"  new_train Visualization & Comparison Suite — Fraction {args.fraction}% ({args.split})", flush=True)
    print(f"  Available modes: {[m['key'] for m in modes]}", flush=True)
    print("=" * 74, flush=True)

    print("\n[1/7] Dataset distribution...", flush=True)
    plot_data_distribution(args.dataset_dir, args.fraction, args.output_dir)

    print("\n[2/7] Training curves...", flush=True)
    plot_training_curves(modes, args.fraction, args.output_dir)

    print("\n[3/7] Multi-metric comparison & delta chart...", flush=True)
    plot_metric_comparison(modes, args.fraction, args.split, args.output_dir)

    print("\n[4/7] RSNA per-IoU localization curve...", flush=True)
    plot_rsna_iou_curve(modes, args.fraction, args.split, args.output_dir)

    print("\n[5/7] Image-level error profile...", flush=True)
    plot_error_profile(modes, args.fraction, args.split, args.output_dir)

    print("\n[6/7] Paired statistical significance tests & comparison tables...", flush=True)
    run_paired_statistical_tests(modes, args.fraction, args.split, args.output_dir)
    save_comparison_tables(modes, args.fraction, args.split, args.output_dir)

    if not args.skip_qualitative:
        print("\n[7/7] Qualitative detections & side-by-side comparison...", flush=True)
        plot_qualitative_examples(
            dataset_dir=args.dataset_dir,
            split=args.split,
            modes=modes,
            output_dir=args.output_dir,
            default_threshold=float(args.threshold),
        )
    else:
        print("\n[7/7] Qualitative detections skipped (--skip-qualitative).", flush=True)

    plot_cross_fraction_efficiency(args.output_dir, split=args.split)
    print(f"\n[Viz] All artifacts saved to: {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[new_train.visualize] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc

"""
statistical_tests.py — Statistical significance tests for experiment comparison.

Implements three tests as specified in Proposal Bab 3.3.4C:
  1. Wilcoxon Signed-Rank Test — per-image score comparison
  2. McNemar's Test — detection decision agreement
  3. Bootstrap Confidence Interval — 95% CI for score difference

Usage:
    python -m src.statistical_tests \\
        --results-a /path/to/model_a_results.json \\
        --results-b /path/to/model_b_results.json \\
        --output /path/to/stats_output.json

The input JSON can be the full output of evaluate_rsna.py, which contains
a top-level "per_image" object, or an older raw per-image result dictionary.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def extract_per_image_results(raw: dict, positive_only: bool = False) -> dict:
    """
    Accept both the new evaluator JSON format and the older raw per-image dict.

    New format:
        {"summary": {...}, "per_image": {"1": {"rsna_score": ...}}}
        {"positive_best": {"per_image": {"1": {"rsna_score": ...}}}}
    Old format:
        {"1": {"rsna_score": ...}}
    """
    if (
        positive_only
        and "positive_best" in raw
        and isinstance(raw["positive_best"], dict)
        and isinstance(raw["positive_best"].get("per_image"), dict)
    ):
        per_image = raw["positive_best"]["per_image"]
    elif positive_only and isinstance(raw.get("per_image_pos_best"), dict):
        per_image = raw["per_image_pos_best"]
    elif "per_image" in raw and isinstance(raw["per_image"], dict):
        per_image = raw["per_image"]
    else:
        per_image = raw

    normalized = {}
    for image_id, entry in per_image.items():
        if not isinstance(entry, dict) or "rsna_score" not in entry:
            continue
        if positive_only and entry.get("has_gt") is False:
            continue
        normalized[str(image_id)] = entry

    return normalized


def wilcoxon_signed_rank(scores_a: list[float], scores_b: list[float]) -> dict:
    """
    Wilcoxon signed-rank test for paired per-image scores.
    H0: median difference = 0
    """
    from scipy.stats import wilcoxon

    differences = np.array(scores_a) - np.array(scores_b)
    # Remove zeros (ties)
    nonzero = differences[differences != 0]

    if len(nonzero) < 10:
        return {
            "test": "Wilcoxon Signed-Rank",
            "statistic": None,
            "p_value": None,
            "significant_005": None,
            "note": f"Too few non-zero differences ({len(nonzero)})"
        }

    stat, p_value = wilcoxon(nonzero)
    return {
        "test": "Wilcoxon Signed-Rank",
        "statistic": float(stat),
        "p_value": float(p_value),
        "significant_005": bool(p_value < 0.05),
        "significant_001": bool(p_value < 0.01),
        "n_pairs": len(scores_a),
        "n_nonzero_diffs": int(len(nonzero)),
        "mean_diff": float(np.mean(differences)),
        "median_diff": float(np.median(differences)),
    }


def mcnemar_test(
    correct_a: list[bool], correct_b: list[bool],
    iou_threshold: float = 0.5
) -> dict:
    """
    McNemar's test for detection decision agreement.
    Compares whether two models make the same correct/incorrect decisions.

    correct_a[i] = True if model A correctly detected image i
    correct_b[i] = True if model B correctly detected image i
    """
    from scipy.stats import chi2

    # Build contingency table
    # b=0 means B wrong, b=1 means B correct
    n00 = sum(1 for a, b in zip(correct_a, correct_b) if not a and not b)  # Both wrong
    n01 = sum(1 for a, b in zip(correct_a, correct_b) if not a and b)      # A wrong, B right
    n10 = sum(1 for a, b in zip(correct_a, correct_b) if a and not b)      # A right, B wrong
    n11 = sum(1 for a, b in zip(correct_a, correct_b) if a and b)          # Both right

    # McNemar's test statistic with continuity correction
    if (n01 + n10) == 0:
        return {
            "test": "McNemar",
            "statistic": 0.0,
            "p_value": 1.0,
            "significant_005": False,
            "contingency": {"both_right": n11, "both_wrong": n00,
                           "a_right_b_wrong": n10, "a_wrong_b_right": n01},
        }

    chi2_stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    p_value = 1 - chi2.cdf(chi2_stat, df=1)

    return {
        "test": "McNemar",
        "statistic": float(chi2_stat),
        "p_value": float(p_value),
        "significant_005": bool(p_value < 0.05),
        "contingency": {
            "both_right": int(n11),
            "both_wrong": int(n00),
            "a_right_b_wrong": int(n10),
            "a_wrong_b_right": int(n01),
        },
        "n_images": len(correct_a),
    }


def bootstrap_ci(
    scores_a: list[float], scores_b: list[float],
    n_bootstrap: int = 1000, ci_level: float = 0.95,
    seed: int = 42
) -> dict:
    """
    Bootstrap confidence interval for the difference in mean scores.
    """
    rng = np.random.RandomState(seed)
    scores_a = np.array(scores_a)
    scores_b = np.array(scores_b)
    n = len(scores_a)

    observed_diff = float(np.mean(scores_a) - np.mean(scores_b))

    boot_diffs = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        diff = np.mean(scores_a[idx]) - np.mean(scores_b[idx])
        boot_diffs.append(diff)

    boot_diffs = np.array(boot_diffs)
    alpha = 1 - ci_level
    ci_lower = float(np.percentile(boot_diffs, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_diffs, 100 * (1 - alpha / 2)))

    # If CI doesn't contain 0, the difference is significant
    significant = (ci_lower > 0) or (ci_upper < 0)

    return {
        "test": "Bootstrap CI",
        "observed_diff": observed_diff,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ci_level": ci_level,
        "significant": bool(significant),
        "n_bootstrap": n_bootstrap,
        "mean_a": float(np.mean(scores_a)),
        "mean_b": float(np.mean(scores_b)),
    }


def run_all_tests(per_image_a: dict, per_image_b: dict, model_a_name: str,
                  model_b_name: str, positive_only: bool = False) -> dict:
    """
    Run all three statistical tests given per-image results from two models.

    per_image_X: dict of {image_id: {"rsna_score": float, "detected_correctly": bool}}
    """
    # Align image IDs
    common_ids = sorted(set(per_image_a.keys()) & set(per_image_b.keys()))
    if len(common_ids) == 0:
        return {"error": "No common image IDs found"}

    scores_a = [per_image_a[i]["rsna_score"] for i in common_ids]
    scores_b = [per_image_b[i]["rsna_score"] for i in common_ids]
    correct_a = [per_image_a[i].get("detected_correctly", False) for i in common_ids]
    correct_b = [per_image_b[i].get("detected_correctly", False) for i in common_ids]

    results = {
        "comparison": f"{model_a_name} vs {model_b_name}",
        "n_images": len(common_ids),
        "positive_only": bool(positive_only),
        "mean_score_a": float(np.mean(scores_a)),
        "mean_score_b": float(np.mean(scores_b)),
        "tests": {
            "wilcoxon": wilcoxon_signed_rank(scores_a, scores_b),
            "mcnemar": mcnemar_test(correct_a, correct_b),
            "bootstrap": bootstrap_ci(scores_a, scores_b),
        }
    }

    return results


def print_results(results: dict) -> None:
    """Pretty-print statistical test results."""
    if "error" in results:
        print(f"\nStatistical test error: {results['error']}\n")
        return

    print(f"\n{'='*65}")
    print(f"  Statistical Tests: {results['comparison']}")
    print(f"{'='*65}")
    print(f"  Images: {results['n_images']}")
    print(f"  Positive-only: {results.get('positive_only', False)}")
    print(f"  Mean Score A: {results['mean_score_a']:.4f}")
    print(f"  Mean Score B: {results['mean_score_b']:.4f}")

    for name, test in results["tests"].items():
        print(f"\n  ── {test['test']} ──")
        if "p_value" in test and test["p_value"] is not None:
            sig = "✅ YES" if test.get("significant_005") else "❌ NO"
            print(f"    p-value: {test['p_value']:.6f}")
            print(f"    Significant (α=0.05): {sig}")
        if "observed_diff" in test:
            print(f"    Observed diff: {test['observed_diff']:.6f}")
            print(f"    95% CI: [{test['ci_lower']:.6f}, {test['ci_upper']:.6f}]")
            sig = "✅ YES" if test.get("significant") else "❌ NO"
            print(f"    Significant: {sig}")
        if "contingency" in test:
            ct = test["contingency"]
            print(f"    Both right: {ct['both_right']}, Both wrong: {ct['both_wrong']}")
            print(f"    A>B: {ct['a_right_b_wrong']}, B>A: {ct['a_wrong_b_right']}")

    print(f"\n{'='*65}\n")


def main():
    parser = argparse.ArgumentParser(description="Statistical significance tests")
    parser.add_argument("--results-a", type=str, required=True,
                        help="Path to model A per-image results JSON")
    parser.add_argument("--results-b", type=str, required=True,
                        help="Path to model B per-image results JSON")
    parser.add_argument("--name-a", type=str, default="Model A")
    parser.add_argument("--name-b", type=str, default="Model B")
    parser.add_argument("--positive-only", action="store_true",
                        help="Compare only images that have ground-truth boxes.")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    with open(args.results_a) as f:
        per_image_a = extract_per_image_results(json.load(f), args.positive_only)
    with open(args.results_b) as f:
        per_image_b = extract_per_image_results(json.load(f), args.positive_only)

    results = run_all_tests(
        per_image_a,
        per_image_b,
        args.name_a,
        args.name_b,
        positive_only=args.positive_only,
    )
    print_results(results)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()

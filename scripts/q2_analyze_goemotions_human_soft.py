"""Evaluate GoEmotions models against true disaggregated human rater vote-shares.

Tests the core CHeD-Emo scientific hypothesis: whether calibrated heterogeneous
OOF distillation trained strictly from binary hard labels recovers the true
empirical human annotator probability distribution p_human (from GoEmotions raw,
211,225 individual rater judgments covering 5,427/5,427 official test comments),
especially on high-disagreement / ambiguous comments.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.q2_analyze_mve import discover_grouped_runs
from src.q2.evaluation import (
    apply_temperature_scaling,
    fit_temperature_scaling,
    holm_bonferroni_adjust,
    paired_bootstrap_test,
)
from src.q2.taxonomy import GOEMOTIONS_LABELS


def _fit_apply_val_platt(
    val_probs: np.ndarray,
    val_targets: np.ndarray,
    test_probs: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Fit per-class Platt scaling (a_c * logit + b_c) strictly on binary validation split.

    Removes any WBCE pos_weight logit offset so comparison against true human soft
    vote-shares cannot be confounded by class-prior shift.
    """
    from scipy.optimize import minimize

    vp = np.clip(val_probs.astype(np.float64), eps, 1.0 - eps)
    tp = np.clip(test_probs.astype(np.float64), eps, 1.0 - eps)
    vz = np.log(vp / (1.0 - vp))
    tz = np.log(tp / (1.0 - tp))
    y = val_targets.astype(np.float64)

    cal_test = np.zeros_like(tp)
    for col in range(vp.shape[1]):
        zc = vz[:, col]
        yc = y[:, col]

        def _nll(params: np.ndarray) -> float:
            a, b = params
            s = np.clip(a * zc + b, -40.0, 40.0)
            # Stable binary cross-entropy with mild L2 regularization on (a - 1, b).
            loss = np.mean(np.logaddexp(0.0, s) - yc * s)
            return float(loss + 1e-4 * ((a - 1.0) ** 2 + b ** 2))

        res = minimize(_nll, x0=np.array([1.0, 0.0]), bounds=[(0.1, 10.0), (-8.0, 8.0)], method="L-BFGS-B")
        a_opt, b_opt = float(res.x[0]), float(res.x[1])
        s_test = np.clip(a_opt * tz[:, col] + b_opt, -40.0, 40.0)
        cal_test[:, col] = 1.0 / (1.0 + np.exp(-s_test))
    return cal_test


def load_goemotions_test_human_soft_targets() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact empirical human vote-share matrix (5427, 28) aligned to simplified test IDs.

    Returns
    -------
    human_soft : np.ndarray, shape (N, 28), float64
        Empirical fraction of human raters endorsing each of the 28 emotions.
    rater_counts : np.ndarray, shape (N,), int32
        Number of human raters per test comment.
    disagreement_mask : np.ndarray, shape (N,), bool
        True iff at least one emotion has fractional vote-share 0 < p < 1.
    """
    from datasets import load_dataset

    ds_simp = load_dataset("google-research-datasets/go_emotions", "simplified")["test"]
    ds_raw = load_dataset("google-research-datasets/go_emotions", "raw")["train"]

    test_ids = [str(x) for x in ds_simp["id"]]
    id_to_row = {cid: idx for idx, cid in enumerate(test_ids)}
    num_test = len(test_ids)
    num_labels = len(GOEMOTIONS_LABELS)

    raw_label_cols = tuple(ds_raw.column_names[9:])
    if raw_label_cols != GOEMOTIONS_LABELS:
        raise RuntimeError(f"GoEmotions raw column mismatch: {raw_label_cols} != {GOEMOTIONS_LABELS}")

    # Single vectorized pass over raw table using pandas for speed (~1s on 211K rows).
    df_raw = ds_raw.to_pandas()
    df_sub = df_raw[df_raw["id"].isin(id_to_row)]
    grouped_mean = df_sub.groupby("id")[list(GOEMOTIONS_LABELS)].mean()
    grouped_cnt = df_sub.groupby("id").size()

    human_soft = np.zeros((num_test, num_labels), dtype=np.float64)
    rater_counts = np.zeros((num_test,), dtype=np.int32)
    missing = 0
    for idx, cid in enumerate(test_ids):
        if cid not in grouped_mean.index:
            missing += 1
            continue
        human_soft[idx] = grouped_mean.loc[cid].to_numpy(dtype=np.float64)
        rater_counts[idx] = int(grouped_cnt.loc[cid])
    if missing > 0:
        raise RuntimeError(f"Missing {missing} simplified test IDs in GoEmotions raw")

    disagreement_mask = np.any((human_soft > 1e-9) & (human_soft < 1.0 - 1e-9), axis=1)
    return human_soft, rater_counts, disagreement_mask


def _row_soft_metrics(human_soft: np.ndarray, probs: np.ndarray, eps: float = 1e-7) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-comment (N,) arrays for SoftBCE, SoftKL, SoftBrier, and Binary JS-Divergence."""
    y = np.clip(np.asarray(human_soft, dtype=np.float64), 0.0, 1.0)
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)

    # Per-element binary cross-entropy to true human soft vote-share.
    bce = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    # Human entropy H(y) so KL(y || p) = BCE(y, p) - H(y) >= 0.
    y_safe = np.clip(y, eps, 1.0 - eps)
    h_y = np.where((y > 0.0) & (y < 1.0), -(y * np.log(y_safe) + (1.0 - y) * np.log(1.0 - y_safe)), 0.0)
    kl = np.maximum(bce - h_y, 0.0)

    brier = (p - y) ** 2

    m = np.clip(0.5 * (y + p), eps, 1.0 - eps)
    kl_ym = np.maximum(-(y * np.log(m) + (1.0 - y) * np.log(1.0 - m)) - h_y, 0.0)
    kl_pm = p * np.log(p / m) + (1.0 - p) * np.log((1.0 - p) / (1.0 - m))
    jsd = np.maximum(0.5 * (kl_ym + kl_pm), 0.0)

    return bce.mean(axis=1), kl.mean(axis=1), brier.mean(axis=1), jsd.mean(axis=1)


def analyze_human_soft_alignment(
    roots: Sequence[Path],
    *,
    baseline_prefix: str = "goemo_baseline_hard",
    iterations: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    groups = discover_grouped_runs(roots)
    if not groups:
        raise FileNotFoundError(f"No completed GoEmotions runs under {[str(r) for r in roots]}")

    human_soft, rater_counts, disagree_mask = load_goemotions_test_human_soft_targets()
    unanimous_mask = ~disagree_mask
    n_total = len(human_soft)

    model_rows: dict[str, dict[str, Any]] = {}
    per_row_cache: dict[str, dict[str, np.ndarray]] = {}

    for prefix, seed_dirs in groups.items():
        vp = np.mean([np.load(d / "val_probs.npy").astype(np.float64) for _, d in seed_dirs], axis=0)
        tp = np.mean([np.load(d / "test_probs.npy").astype(np.float64) for _, d in seed_dirs], axis=0)
        vt = np.load(seed_dirs[0][1] / "val_targets.npy").astype(np.int8)
        if len(tp) != n_total:
            raise ValueError(f"Expected {n_total} GoEmotions test rows for {prefix}, got {len(tp)}")

        # Fit post-hoc temperature & per-class Platt scaling strictly on binary validation split
        # (zero test / human-soft leakage; Platt removes WBCE pos_weight offset for a steelman comparison).
        val_temp = fit_temperature_scaling(vp, vt, source_split="validation", task_type="multi_label")
        tp_cal = apply_temperature_scaling(tp, val_temp, task_type="multi_label")
        tp_platt = _fit_apply_val_platt(vp, vt, tp)

        rec: dict[str, Any] = {
            "seeds": [s for s, _ in seed_dirs],
            "val_fitted_temperature": round(float(val_temp), 5),
        }
        per_row_cache[prefix] = {}
        for mode, arr in (("raw", tp), ("val_temp_scaled", tp_cal), ("val_platt_calibrated", tp_platt)):
            bce_r, kl_r, brier_r, jsd_r = _row_soft_metrics(human_soft, arr)
            per_row_cache[prefix][f"{mode}_soft_bce"] = bce_r
            per_row_cache[prefix][f"{mode}_soft_kl"] = kl_r
            per_row_cache[prefix][f"{mode}_soft_brier"] = brier_r
            per_row_cache[prefix][f"{mode}_soft_jsd"] = jsd_r

            rec[mode] = {}
            for sub_name, mask in (
                ("all", np.ones(n_total, dtype=bool)),
                ("disagreement", disagree_mask),
                ("unanimous", unanimous_mask),
            ):
                rec[mode][sub_name] = {
                    "n": int(mask.sum()),
                    "soft_bce": float(bce_r[mask].mean()),
                    "soft_kl": float(kl_r[mask].mean()),
                    "soft_brier": float(brier_r[mask].mean()),
                    "soft_jsd": float(jsd_r[mask].mean()),
                }
        model_rows[prefix] = rec

    contrasts: list[dict[str, Any]] = []
    if baseline_prefix in per_row_cache:
        dummy_y = np.zeros((n_total, 1), dtype=np.int8)

        def _mean_fn(_y: np.ndarray, vals: np.ndarray) -> float:
            return float(np.mean(vals))

        raw_ps: list[float] = []
        for prefix in groups:
            if prefix == baseline_prefix:
                continue
            for metric_key in (
                "raw_soft_bce",
                "val_platt_calibrated_soft_bce",
                "val_platt_calibrated_soft_brier",
                "val_platt_calibrated_soft_jsd",
            ):
                b_vec = per_row_cache[baseline_prefix][metric_key]
                t_vec = per_row_cache[prefix][metric_key]
                for sub_name, mask in (("all", np.ones(n_total, dtype=bool)), ("disagreement", disagree_mask)):
                    stats = paired_bootstrap_test(
                        dummy_y[mask],
                        b_vec[mask],
                        t_vec[mask],
                        _mean_fn,
                        iterations=iterations,
                        seed=seed,
                    )
                    contrasts.append(
                        {
                            "contrast": f"{prefix} - {baseline_prefix}",
                            "metric": f"{metric_key}[{sub_name}]",
                            **stats,
                        }
                    )
                    raw_ps.append(stats["p_raw"])
        adj_ps = holm_bonferroni_adjust(raw_ps)
        for row, p_adj in zip(contrasts, adj_ps):
            row["p_holm"] = float(p_adj)

    return {
        "dataset": "goemotions_raw_human_soft_test",
        "n_test": int(n_total),
        "n_disagreement": int(disagree_mask.sum()),
        "n_unanimous": int(unanimous_mask.sum()),
        "mean_raters_per_comment": round(float(rater_counts.mean()), 3),
        "baseline_prefix": baseline_prefix,
        "models": model_rows,
        "paired_contrasts": contrasts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze GoEmotions alignment to true human soft vote-shares.")
    parser.add_argument("--roots", nargs="+", required=True)
    parser.add_argument("--baseline-prefix", default="goemo_baseline_hard")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/q2_goemotions_human_soft")
    args = parser.parse_args()

    report = analyze_human_soft_alignment(
        [Path(r) for r in args.roots],
        baseline_prefix=args.baseline_prefix,
        iterations=args.iterations,
        seed=args.seed,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "human_soft_alignment_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote human soft-label alignment report to {out_path}")
    print(
        f"Test comments: {report['n_test']} (disagreement={report['n_disagreement']}, "
        f"unanimous={report['n_unanimous']}, mean_raters={report['mean_raters_per_comment']})\n"
    )
    for prefix, rec in report["models"].items():
        r_all = rec["raw"]["all"]
        p_all = rec["val_platt_calibrated"]["all"]
        p_dis = rec["val_platt_calibrated"]["disagreement"]
        p_uni = rec["val_platt_calibrated"]["unanimous"]
        print(
            f"{prefix:34s} | Raw SoftBCE={r_all['soft_bce']:.5f} "
            f"| Platt SoftBCE={p_all['soft_bce']:.5f} KL={p_all['soft_kl']:.5f} "
            f"Brier={p_all['soft_brier']:.5f} JSD={p_all['soft_jsd']:.5f} "
            f"| Disag BCE={p_dis['soft_bce']:.5f} | Unan BCE={p_uni['soft_bce']:.5f}"
        )

    if report["paired_contrasts"]:
        print("\n--- Paired Bootstrap vs Baseline (Holm-Bonferroni, negative delta = BETTER alignment) ---")
        for row in report["paired_contrasts"]:
            if "val_platt_calibrated" in row["metric"]:
                print(
                    f"{row['contrast']:48s} | {row['metric']:42s} | delta={row['point_delta']:+.6f} "
                    f"| 95% CI [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] | p_holm={row['p_holm']:.4f}"
                )


if __name__ == "__main__":
    main()

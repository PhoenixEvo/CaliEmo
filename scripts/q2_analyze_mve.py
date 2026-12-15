"""Aggregate 3-seed / 5-seed Kaggle MVE runs, evaluate Kill Gate M2, and run paired bootstrap.

Usage (after downloading Kaggle outputs):
    kaggle kernels output nhatphatnguyen/emovis-q2-hage-mve-vigo -p outputs/kaggle_results/hage_mve_vigo
    kaggle kernels output nhatphatnguyen/emovis-q2-pragmo-mve-vigo -p outputs/kaggle_results/pragmo_mve_vigo
    python scripts/q2_analyze_mve.py \
        --roots outputs/kaggle_results/hage_mve_vigo outputs/kaggle_results/pragmo_mve_vigo \
        --dataset vigoemotions \
        --baseline-prefix vigo_baseline_wbce \
        --output-dir outputs/q2_mve_analysis
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.q2.emoji_cache import extract_affective_symbols
from src.q2.evaluation import (
    apply_temperature_scaling,
    binarize_probabilities,
    compute_calibration_metrics,
    compute_exact_metrics,
    compute_semantic_f1,
    fit_greedy_thresholds,
    fit_shrunk_thresholds,
    fit_temperature_scaling,
    holm_bonferroni_adjust,
    paired_bootstrap_test,
    select_shrinkage_kappa_cv,
)
from src.q2.taxonomy import (
    GOEMOTIONS_LABELS,
    SEMEVAL2018_LABELS,
    UIT_VSMEC_LABELS,
    VIGO_LABELS,
    build_taxonomy_similarity_matrix,
)

SEED_SUFFIX_RE = re.compile(r"^(?P<prefix>.+)_s(?P<seed>\d+)$")

LABELS_BY_DATASET = {
    "vigoemotions": VIGO_LABELS,
    "goemotions": GOEMOTIONS_LABELS,
    "semeval2018": SEMEVAL2018_LABELS,
    "uit_vsmec": UIT_VSMEC_LABELS,
}


def discover_grouped_runs(roots: Sequence[Path]) -> dict[str, list[tuple[int, Path]]]:
    """Find all run directories containing val_probs.npy & test_probs.npy grouped by prefix."""
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for val_file in root.rglob("val_probs.npy"):
            run_dir = val_file.parent.resolve()
            if run_dir in seen or not (run_dir / "test_probs.npy").is_file():
                continue
            seen.add(run_dir)
            match = SEED_SUFFIX_RE.match(run_dir.name)
            if match:
                prefix = match.group("prefix")
                seed = int(match.group("seed"))
            else:
                prefix = run_dir.name
                seed = 0
            groups[prefix].append((seed, run_dir))

    for prefix in list(groups.keys()):
        groups[prefix].sort(key=lambda item: item[0])
    return dict(sorted(groups.items()))


def _argmax_onehot(probs: np.ndarray) -> np.ndarray:
    preds = np.zeros_like(probs, dtype=np.int8)
    preds[np.arange(len(probs)), probs.argmax(axis=1)] = 1
    return preds


def _summarize_group(
    prefix: str,
    seed_dirs: list[tuple[int, Path]],
    label_names: tuple[str, ...],
    *,
    task_type: str = "multi_label",
    symbol_mask: np.ndarray | None = None,
    unicode_mask: np.ndarray | None = None,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    val_probs_list = []
    test_probs_list = []
    rand_ctrl_list = []
    val_targets = None
    test_targets = None
    per_seed_mf1_greedy: list[float] = []
    per_seed_mf1_shrunk: list[float] = []
    seeds: list[int] = []

    sim_hier = build_taxonomy_similarity_matrix(label_names, scheme="hierarchical")
    sim_plut = build_taxonomy_similarity_matrix(label_names, scheme="plutchik")
    weak_k = min(8, len(label_names))

    for seed, run_dir in seed_dirs:
        vp = np.load(run_dir / "val_probs.npy").astype(np.float64)
        tp = np.load(run_dir / "test_probs.npy").astype(np.float64)
        vt = np.load(run_dir / "val_targets.npy").astype(np.int8)
        tt = np.load(run_dir / "test_targets.npy").astype(np.int8)

        if val_targets is None:
            val_targets = vt
            test_targets = tt
        else:
            if not np.array_equal(val_targets, vt) or not np.array_equal(test_targets, tt):
                raise ValueError(f"Target mismatch inside group {prefix} seed {seed}")

        val_probs_list.append(vp)
        test_probs_list.append(tp)
        seeds.append(seed)

        rc_path = run_dir / "test_probs_random_emoji_control.npy"
        if rc_path.is_file():
            rand_ctrl_list.append(np.load(rc_path).astype(np.float64))

        if task_type == "single_label":
            tp_oh = _argmax_onehot(tp)
            g_m, _, _ = compute_exact_metrics(tt, tp_oh.astype(np.float64), 0.5, label_names=label_names, weak_k=weak_k)
            per_seed_mf1_greedy.append(float(g_m["macro_f1"]))
            per_seed_mf1_shrunk.append(float(g_m["macro_f1"]))
        else:
            g_tau = fit_greedy_thresholds(vp, vt, source_split="validation")
            g_m, _, _ = compute_exact_metrics(tt, tp, g_tau, label_names=label_names, weak_k=weak_k)
            per_seed_mf1_greedy.append(float(g_m["macro_f1"]))

            k_best, _ = select_shrinkage_kappa_cv(vp, vt, source_split="validation", num_folds=5, seed=seed)
            s_fit = fit_shrunk_thresholds(vp, vt, source_split="validation", kappa=k_best, smoothing_eps=1.0)
            s_m, _, _ = compute_exact_metrics(tt, tp, s_fit.thresholds, label_names=label_names, weak_k=weak_k)
            per_seed_mf1_shrunk.append(float(s_m["macro_f1"]))

    assert val_targets is not None and test_targets is not None
    ens_val = np.mean(val_probs_list, axis=0)
    ens_test = np.mean(test_probs_list, axis=0)

    if task_type == "single_label":
        val_oh = _argmax_onehot(ens_val)
        preds_g = _argmax_onehot(ens_test)
        preds_s = preds_g
        val_g, _, _ = compute_exact_metrics(val_targets, val_oh.astype(np.float64), 0.5, label_names=label_names, weak_k=weak_k)
        test_g, _, _ = compute_exact_metrics(test_targets, preds_g.astype(np.float64), 0.5, label_names=label_names, weak_k=weak_k)
        test_cont, _, _ = compute_exact_metrics(test_targets, ens_test, 0.5, label_names=label_names, weak_k=weak_k)
        test_g["macro_ap"] = test_cont["macro_ap"]
        val_s = val_g
        test_s = test_g
        best_kappa = 0.0
    else:
        # Ensemble thresholds strictly on averaged validation probabilities.
        ens_greedy_tau = fit_greedy_thresholds(ens_val, val_targets, source_split="validation")
        val_g, _, _ = compute_exact_metrics(val_targets, ens_val, ens_greedy_tau, label_names=label_names, weak_k=weak_k)
        test_g, _, preds_g = compute_exact_metrics(test_targets, ens_test, ens_greedy_tau, label_names=label_names, weak_k=weak_k)

        best_kappa, _ = select_shrinkage_kappa_cv(
            ens_val, val_targets, source_split="validation", num_folds=5, seed=bootstrap_seed
        )
        ens_shrunk = fit_shrunk_thresholds(
            ens_val, val_targets, source_split="validation", kappa=best_kappa, smoothing_eps=1.0
        )
        val_s, _, _ = compute_exact_metrics(val_targets, ens_val, ens_shrunk.thresholds, label_names=label_names, weak_k=weak_k)
        test_s, _, preds_s = compute_exact_metrics(test_targets, ens_test, ens_shrunk.thresholds, label_names=label_names, weak_k=weak_k)

    sem_h = compute_semantic_f1(test_targets, preds_s, sim_hier)
    sem_p = compute_semantic_f1(test_targets, preds_s, sim_plut)
    cal_raw = compute_calibration_metrics(test_targets, ens_test)
    temp = fit_temperature_scaling(ens_val, val_targets, source_split="validation", task_type=task_type)
    cal_scaled = compute_calibration_metrics(
        test_targets, apply_temperature_scaling(ens_test, temp, task_type=task_type)
    )

    subgroups: dict[str, Any] = {}
    for sub_name, mask in (("any_symbol", symbol_mask), ("unicode_emoji", unicode_mask)):
        if mask is None or len(mask) != len(test_targets):
            continue
        for flag_label, cond in (("present", mask > 0.5), ("absent", mask <= 0.5)):
            idx = np.flatnonzero(cond)
            if len(idx) == 0:
                continue
            if task_type == "single_label":
                em, _, _ = compute_exact_metrics(
                    test_targets[idx], preds_s[idx].astype(np.float64), 0.5, label_names=label_names, weak_k=weak_k
                )
                em_c, _, _ = compute_exact_metrics(
                    test_targets[idx], ens_test[idx], 0.5, label_names=label_names, weak_k=weak_k
                )
                em["macro_ap"] = em_c["macro_ap"]
            else:
                em, _, _ = compute_exact_metrics(
                    test_targets[idx], ens_test[idx], ens_shrunk.thresholds, label_names=label_names, weak_k=weak_k
                )
            subgroups[f"{sub_name}_{flag_label}"] = {
                "n": int(len(idx)),
                "macro_f1": float(em["macro_f1"]),
                "macro_ap": float(em["macro_ap"]),
            }

    rand_ctrl_summary: dict[str, Any] = {}
    if len(rand_ctrl_list) == len(test_probs_list) and task_type != "single_label":
        ens_rc = np.mean(rand_ctrl_list, axis=0)
        rc_full, _, _ = compute_exact_metrics(test_targets, ens_rc, ens_shrunk.thresholds, label_names=label_names, weak_k=weak_k)
        rand_ctrl_summary["full_test_macro_f1"] = float(rc_full["macro_f1"])
        rand_ctrl_summary["delta_real_minus_random_full"] = float(test_s["macro_f1"] - rc_full["macro_f1"])
        if symbol_mask is not None and len(symbol_mask) == len(test_targets):
            p_idx = np.flatnonzero(symbol_mask > 0.5)
            rc_sub, _, _ = compute_exact_metrics(
                test_targets[p_idx], ens_rc[p_idx], ens_shrunk.thresholds, label_names=label_names, weak_k=weak_k
            )
            real_sub = subgroups["any_symbol_present"]["macro_f1"]
            rand_ctrl_summary["symbol_present_random_macro_f1"] = float(rc_sub["macro_f1"])
            rand_ctrl_summary["delta_real_minus_random_symbol_present"] = float(real_sub - rc_sub["macro_f1"])

    sd_g = float(np.std(per_seed_mf1_greedy, ddof=1)) if len(per_seed_mf1_greedy) > 1 else 0.0
    sd_s = float(np.std(per_seed_mf1_shrunk, ddof=1)) if len(per_seed_mf1_shrunk) > 1 else 0.0

    return {
        "prefix": prefix,
        "seeds": seeds,
        "seed_mean_mf1_greedy": float(np.mean(per_seed_mf1_greedy)),
        "seed_sd_mf1_greedy": sd_g,
        "seed_mean_mf1_shrunk": float(np.mean(per_seed_mf1_shrunk)),
        "seed_sd_mf1_shrunk": sd_s,
        "ensemble_greedy": {
            "val_macro_f1": float(val_g["macro_f1"]),
            "test_macro_f1": float(test_g["macro_f1"]),
            "val_minus_test_gap": float(val_g["macro_f1"] - test_g["macro_f1"]),
            "test_weak_k_f1": float(test_g["weak_k_f1"]),
            "test_macro_ap": float(test_g["macro_ap"]),
        },
        "ensemble_shrunk": {
            "selected_kappa": float(best_kappa),
            "val_macro_f1": float(val_s["macro_f1"]),
            "test_macro_f1": float(test_s["macro_f1"]),
            "val_minus_test_gap": float(val_s["macro_f1"] - test_s["macro_f1"]),
            "test_micro_f1": float(test_s["micro_f1"]),
            "test_weak_k_f1": float(test_s["weak_k_f1"]),
            "test_macro_ap": float(test_s["macro_ap"]),
            "test_sem_f1_hier": float(sem_h["macro_semantic_f1"]),
            "test_sem_f1_plut": float(sem_p["macro_semantic_f1"]),
            "test_zero_sim_fp_rate": float(sem_h["zero_similarity_fp_rate"]),
        },
        "calibration": {
            "raw_macro_ece": float(cal_raw["macro_ece"]),
            "scaled_macro_ece": float(cal_scaled["macro_ece"]),
            "fitted_temperature": float(temp),
            "raw_nll": float(cal_raw["nll_soft_bce"]),
            "scaled_nll": float(cal_scaled["nll_soft_bce"]),
        },
        "subgroups": subgroups,
        "random_emoji_control": rand_ctrl_summary,
        "_arrays": {
            "test_targets": test_targets,
            "ens_test": ens_test,
            "preds_shrunk": preds_s,
            "preds_greedy": preds_g,
        },
    }


def analyze_mve_directory(
    roots: Sequence[Path],
    *,
    dataset: str = "vigoemotions",
    baseline_prefix: str | None = None,
    iterations: int = 10000,
    seed: int = 42,
    data_dir: str | Path = "data/vigoemotions",
    docs_dir: str | Path = "docs",
) -> dict[str, Any]:
    groups = discover_grouped_runs(roots)
    if not groups:
        raise FileNotFoundError(f"No completed run directories found under {[str(r) for r in roots]}")

    label_names = LABELS_BY_DATASET[dataset]
    sim_hier = build_taxonomy_similarity_matrix(label_names, scheme="hierarchical")

    symbol_mask = None
    unicode_mask = None
    if dataset == "vigoemotions" and (Path(data_dir) / "test.csv").is_file():
        from src.core.data_audit import load_split as load_vigo_split

        test_split = load_vigo_split(Path(data_dir) / "test.csv", "test")
        raw_texts = test_split.frame["text"].astype(str).tolist()
        symbol_mask = np.array(
            [1.0 if extract_affective_symbols(t, include_emoticons=True) else 0.0 for t in raw_texts],
            dtype=np.float32,
        )
        unicode_mask = np.array(
            [1.0 if extract_affective_symbols(t, include_emoticons=False) else 0.0 for t in raw_texts],
            dtype=np.float32,
        )

    task_type = "single_label" if dataset == "uit_vsmec" else "multi_label"
    summaries: dict[str, dict[str, Any]] = {}
    for prefix, seed_dirs in groups.items():
        summaries[prefix] = _summarize_group(
            prefix,
            seed_dirs,
            label_names,
            task_type=task_type,
            symbol_mask=symbol_mask,
            unicode_mask=unicode_mask,
            bootstrap_seed=seed,
        )

    paired_contrasts: list[dict[str, Any]] = []
    if baseline_prefix and baseline_prefix in summaries:
        base = summaries[baseline_prefix]["_arrays"]
        y_true = base["test_targets"]

        def _macro_f1_fn(yt: np.ndarray, yp: np.ndarray) -> float:
            tp = np.sum((yt == 1) & (yp == 1), axis=0, dtype=np.float64)
            fp = np.sum((yt == 0) & (yp == 1), axis=0, dtype=np.float64)
            fn = np.sum((yt == 1) & (yp == 0), axis=0, dtype=np.float64)
            denom = 2.0 * tp + fp + fn
            f1 = np.where(denom > 0.0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
            return float(np.mean(f1))

        def _precompute_sem_credit(yt: np.ndarray, yp: np.ndarray) -> np.ndarray:
            # Returns stacked (N, 4, K): [yt, yp, yp * best_gold_match, yt * best_pred_match]
            yb = yt.astype(bool)
            pb = yp.astype(bool)
            bgm = np.stack([(yb * sim_hier[k][None, :]).max(axis=1) for k in range(len(label_names))], axis=1)
            bpm = np.stack([(pb * sim_hier[k][None, :]).max(axis=1) for k in range(len(label_names))], axis=1)
            return np.stack([yb.astype(np.float64), pb.astype(np.float64), pb * bgm, yb * bpm], axis=1)

        def _sem_f1_fast(_yt: np.ndarray, packed: np.ndarray) -> float:
            gold_c = packed[:, 0, :].sum(axis=0)
            pred_c = packed[:, 1, :].sum(axis=0)
            stp_p = packed[:, 2, :].sum(axis=0)
            stp_r = packed[:, 3, :].sum(axis=0)
            cp = np.where(pred_c > 0.0, stp_p / np.maximum(pred_c, 1.0), 0.0)
            cr = np.where(gold_c > 0.0, stp_r / np.maximum(gold_c, 1.0), 0.0)
            den = cp + cr
            cf1 = np.where(den > 0.0, 2.0 * cp * cr / np.maximum(den, 1e-12), 0.0)
            return float(np.mean(cf1))

        def _map_fn(yt: np.ndarray, probs: np.ndarray) -> float:
            order = np.argsort(-probs, axis=0, kind="mergesort")
            y_sorted = np.take_along_axis(yt, order, axis=0).astype(np.float64)
            tp_cum = np.cumsum(y_sorted, axis=0)
            ranks = np.arange(1, yt.shape[0] + 1, dtype=np.float64)[:, None]
            prec = tp_cum / ranks
            pos = y_sorted.sum(axis=0)
            ap = np.where(pos > 0.0, (prec * y_sorted).sum(axis=0) / np.maximum(pos, 1.0), 0.0)
            return float(np.mean(ap))

        base_sem_packed = _precompute_sem_credit(y_true, base["preds_shrunk"])
        raw_ps: list[float] = []
        for prefix, item in summaries.items():
            if prefix == baseline_prefix:
                continue
            treat = item["_arrays"]
            treat_sem_packed = _precompute_sem_credit(y_true, treat["preds_shrunk"])
            for metric_name, b_arr, t_arr, fn in (
                ("macro_f1_shrunk", base["preds_shrunk"], treat["preds_shrunk"], _macro_f1_fn),
                ("macro_semantic_f1", base_sem_packed, treat_sem_packed, _sem_f1_fast),
                ("macro_ap", base["ens_test"], treat["ens_test"], _map_fn),
            ):
                stats = paired_bootstrap_test(y_true, b_arr, t_arr, fn, iterations=iterations, seed=seed)
                paired_contrasts.append(
                    {
                        "contrast": f"{prefix} - {baseline_prefix}",
                        "metric": metric_name,
                        **stats,
                    }
                )
                raw_ps.append(stats["p_raw"])

        adj_ps = holm_bonferroni_adjust(raw_ps)
        for rec, p_adj in zip(paired_contrasts, adj_ps):
            rec["p_holm"] = float(p_adj)

    # Strip internal numpy arrays before JSON serialization.
    clean_summaries = {k: {fk: fv for fk, fv in v.items() if fk != "_arrays"} for k, v in summaries.items()}
    return {
        "dataset": dataset,
        "baseline_prefix": baseline_prefix,
        "bootstrap_iterations": iterations,
        "groups": clean_summaries,
        "paired_contrasts": paired_contrasts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Q2 Kaggle MVE results with paired bootstrap.")
    parser.add_argument("--roots", nargs="+", required=True)
    parser.add_argument("--dataset", default="vigoemotions", choices=list(LABELS_BY_DATASET.keys()))
    parser.add_argument("--baseline-prefix", default="vigo_baseline_wbce")
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/q2_mve_analysis")
    args = parser.parse_args()

    report = analyze_mve_directory(
        [Path(r) for r in args.roots],
        dataset=args.dataset,
        baseline_prefix=args.baseline_prefix,
        iterations=args.iterations,
        seed=args.seed,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mve_analysis_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote MVE analysis to {out_path}\n")

    for prefix, item in report["groups"].items():
        s = item["ensemble_shrunk"]
        c = item["calibration"]
        print(
            f"{prefix:30s} (seeds={item['seeds']}) | MF1(shrunk)={s['test_macro_f1']:.4f} "
            f"(gap={s['val_minus_test_gap']:+.4f}) | Weak8={s['test_weak_k_f1']:.4f} "
            f"| mAP={s['test_macro_ap']:.4f} | SemF1(H)={s['test_sem_f1_hier']:.4f} "
            f"| ZeroSimFP={s['test_zero_sim_fp_rate']:.4f} | ECE={c['raw_macro_ece']:.4f}->{c['scaled_macro_ece']:.4f}"
        )

    if report["paired_contrasts"]:
        print("\n--- Paired Bootstrap Contrasts (Holm-Bonferroni Adjusted) ---")
        for row in report["paired_contrasts"]:
            print(
                f"{row['contrast']:48s} | {row['metric']:18s} | delta={row['point_delta']:+.5f} "
                f"| 95% CI [{row['ci_low']:+.5f}, {row['ci_high']:+.5f}] "
                f"| p_raw={row['p_raw']:.4f} | p_holm={row['p_holm']:.4f}"
            )


if __name__ == "__main__":
    main()

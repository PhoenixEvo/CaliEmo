"""CPU-only Step 1 Q2 audit on canonical ViGoEmotions splits and verified saved ensembles.

This script performs zero training and never modifies canonical data, configs, or reports.
It audits:
1. Dual-Signed Asymmetric Label Graphs (A_pos, A_neg) on canonical ViGoEmotions train.
2. Q2 evaluation baselines (Exact MF1, Weak-8 F1, mAP, Semantic F1 under Hierarchical &
   Plutchik taxonomies, ECE, NLL, Temperature Scaling, and Greedy vs. Empirical-Bayes
   Shrunk Thresholding Val->Test generalization gap) on archived verified ensembles.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.data_audit import load_split
from src.q2.evaluation import (
    apply_temperature_scaling,
    binarize_probabilities,
    compute_calibration_metrics,
    compute_exact_metrics,
    compute_semantic_f1,
    fit_greedy_thresholds,
    fit_shrunk_thresholds,
    fit_temperature_scaling,
    select_shrinkage_kappa_cv,
)
from src.q2.taxonomy import (
    VIGO_LABELS,
    build_signed_label_graphs,
    build_taxonomy_similarity_matrix,
)

VERIFIED_RUNS = {
    "4a_A0_cls_wbce": REPO_ROOT / "artifacts" / "verified" / "4a_A0_baseline_cls_wbce",
    "4a_A1_cls_asl": REPO_ROOT / "artifacts" / "verified" / "4a_A1_text_cls_asl",
    "4a_A2_emovis_asl": REPO_ROOT / "artifacts" / "verified" / "4a_A2_emovis_mean_asl",
    "4a_A3_emovis_asl_cb": REPO_ROOT / "artifacts" / "verified" / "4a_A3_emovis_mean_asl_cb",
}


def _load_seed_ensemble(run_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    val_list = []
    test_list = []
    seeds = []
    for seed_dir in sorted(run_dir.iterdir()):
        if not seed_dir.is_dir():
            continue
        vp = seed_dir / "val_probs.npy"
        tp = seed_dir / "test_probs.npy"
        if vp.exists() and tp.exists():
            val_list.append(np.load(vp).astype(np.float64))
            test_list.append(np.load(tp).astype(np.float64))
            seeds.append(seed_dir.name)
    if not val_list:
        raise FileNotFoundError(f"No seed probability arrays found under {run_dir}")
    return np.mean(val_list, axis=0), np.mean(test_list, axis=0), seeds


def _top_edges(matrix: np.ndarray, labels: tuple[str, ...], top_n: int = 12) -> list[dict[str, Any]]:
    pairs = []
    k = len(labels)
    for i in range(k):
        for j in range(k):
            if i != j and matrix[i, j] > 0.0:
                pairs.append((float(matrix[i, j]), labels[i], labels[j]))
    pairs.sort(reverse=True)
    return [{"src": src, "dst": dst, "weight": round(w, 4)} for w, src, dst in pairs[:top_n]]


def main() -> None:
    data_dir = REPO_ROOT / "data" / "vigoemotions"
    train_split = load_split(data_dir / "train.csv", "train")
    val_split = load_split(data_dir / "val.csv", "validation")
    test_split = load_split(data_dir / "test.csv", "test")

    graphs = build_signed_label_graphs(
        train_split.targets,
        VIGO_LABELS,
        source_split="train",
    )
    sim_hier = build_taxonomy_similarity_matrix(VIGO_LABELS, scheme="hierarchical")
    sim_plut = build_taxonomy_similarity_matrix(VIGO_LABELS, scheme="plutchik")

    # Identify top unnormalized positive entailment edges and strongest negative PMI pairs.
    raw_pos = np.where((graphs.conditional_probs >= 0.08) & (graphs.pmi > 0.0), graphs.conditional_probs, 0.0)
    np.fill_diagonal(raw_pos, 0.0)
    raw_neg = np.where(graphs.pmi <= -0.50, -graphs.pmi, 0.0)
    np.fill_diagonal(raw_neg, 0.0)

    graph_summary = {
        "metadata": graphs.metadata,
        "top_positive_entailment_edges": _top_edges(raw_pos, VIGO_LABELS, top_n=12),
        "top_negative_pmi_pairs": _top_edges(raw_neg, VIGO_LABELS, top_n=12),
    }

    ensemble_audits: dict[str, Any] = {}
    for name, run_dir in VERIFIED_RUNS.items():
        if not run_dir.exists():
            continue
        val_probs, test_probs, seeds = _load_seed_ensemble(run_dir)

        # 1. Standard greedy threshold (AMI 2027 baseline protocol)
        greedy_tau = fit_greedy_thresholds(val_probs, val_split.targets, source_split="validation")
        val_greedy, _, _ = compute_exact_metrics(val_split.targets, val_probs, greedy_tau, label_names=VIGO_LABELS)
        test_greedy, _, test_preds_greedy = compute_exact_metrics(
            test_split.targets, test_probs, greedy_tau, label_names=VIGO_LABELS
        )

        # 2. Nested-CV Empirical-Bayes Shrunk threshold (strictly validation-only)
        best_kappa, cv_scores = select_shrinkage_kappa_cv(
            val_probs, val_split.targets, source_split="validation", num_folds=5, seed=42
        )
        shrunk_fit = fit_shrunk_thresholds(
            val_probs, val_split.targets, source_split="validation", kappa=best_kappa, smoothing_eps=1.0
        )
        val_shrunk, _, _ = compute_exact_metrics(
            val_split.targets, val_probs, shrunk_fit.thresholds, label_names=VIGO_LABELS
        )
        test_shrunk, _, test_preds_shrunk = compute_exact_metrics(
            test_split.targets, test_probs, shrunk_fit.thresholds, label_names=VIGO_LABELS
        )

        # 3. Semantic F1 under both decoupled external taxonomies
        sem_hier_greedy = compute_semantic_f1(test_split.targets, test_preds_greedy, sim_hier)
        sem_plut_greedy = compute_semantic_f1(test_split.targets, test_preds_greedy, sim_plut)
        sem_hier_shrunk = compute_semantic_f1(test_split.targets, test_preds_shrunk, sim_hier)

        # 4. Calibration before & after validation-only temperature scaling
        cal_raw = compute_calibration_metrics(test_split.targets, test_probs)
        temp = fit_temperature_scaling(val_probs, val_split.targets, source_split="validation")
        cal_scaled = compute_calibration_metrics(
            test_split.targets, apply_temperature_scaling(test_probs, temp)
        )

        ensemble_audits[name] = {
            "seeds": seeds,
            "greedy": {
                "val_macro_f1": round(float(val_greedy["macro_f1"]), 5),
                "test_macro_f1": round(float(test_greedy["macro_f1"]), 5),
                "val_minus_test_gap": round(float(val_greedy["macro_f1"] - test_greedy["macro_f1"]), 5),
                "test_weak8_f1": round(float(test_greedy["weak_k_f1"]), 5),
                "test_macro_ap": round(float(test_greedy["macro_ap"]), 5),
                "test_sem_f1_hier": round(float(sem_hier_greedy["macro_semantic_f1"]), 5),
                "test_sem_f1_plut": round(float(sem_plut_greedy["macro_semantic_f1"]), 5),
                "test_zero_sim_fp_rate": round(float(sem_hier_greedy["zero_similarity_fp_rate"]), 5),
            },
            "shrunk_eb": {
                "selected_kappa": best_kappa,
                "global_prior_tau": round(float(shrunk_fit.global_prior), 4),
                "val_macro_f1": round(float(val_shrunk["macro_f1"]), 5),
                "test_macro_f1": round(float(test_shrunk["macro_f1"]), 5),
                "val_minus_test_gap": round(float(val_shrunk["macro_f1"] - test_shrunk["macro_f1"]), 5),
                "test_weak8_f1": round(float(test_shrunk["weak_k_f1"]), 5),
                "test_sem_f1_hier": round(float(sem_hier_shrunk["macro_semantic_f1"]), 5),
                "cv_scores": {str(k): round(v, 5) for k, v in cv_scores.items()},
            },
            "calibration": {
                "raw_micro_ece": round(cal_raw["micro_ece"], 5),
                "raw_macro_ece": round(cal_raw["macro_ece"], 5),
                "raw_nll": round(cal_raw["nll_soft_bce"], 5),
                "raw_brier": round(cal_raw["brier_score"], 5),
                "fitted_temperature": round(temp, 4),
                "scaled_micro_ece": round(cal_scaled["micro_ece"], 5),
                "scaled_macro_ece": round(cal_scaled["macro_ece"], 5),
                "scaled_nll": round(cal_scaled["nll_soft_bce"], 5),
            },
        }

    out_dir = REPO_ROOT / "outputs" / "q2_step1_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "audit_summary.json"
    payload = {
        "canonical_dataset": "data/vigoemotions (strictly excluding vigoemotions_extended)",
        "signed_label_graph_audit": graph_summary,
        "verified_ensemble_audits": ensemble_audits,
    }
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print(f"Wrote Step 1 Q2 audit summary to {out_path}")
    print("\n--- Signed Label Graph Summary (Canonical ViGoEmotions Train) ---")
    print(json.dumps(graph_summary["metadata"], indent=2))
    print("Top Positive Entailment Edges:")
    for edge in graph_summary["top_positive_entailment_edges"][:8]:
        print(f"  {edge['src']:15s} -> {edge['dst']:15s}  P(dst|src)={edge['weight']:.4f}")
    print("Top Negative PMI Exclusion Pairs:")
    for edge in graph_summary["top_negative_pmi_pairs"][:8]:
        print(f"  {edge['src']:15s} x  {edge['dst']:15s}  -PMI={edge['weight']:.4f}")

    print("\n--- Verified Ensemble Q2 Metrics Audit (Test n=2,067) ---")
    for name, res in ensemble_audits.items():
        g = res["greedy"]
        s = res["shrunk_eb"]
        c = res["calibration"]
        print(
            f"{name:22s} | Greedy MF1={g['test_macro_f1']:.4f} (gap={g['val_minus_test_gap']:+.4f}) "
            f"| Shrunk(k={s['selected_kappa']:g}) MF1={s['test_macro_f1']:.4f} (gap={s['val_minus_test_gap']:+.4f}) "
            f"| SemF1(H/P)={g['test_sem_f1_hier']:.4f}/{g['test_sem_f1_plut']:.4f} "
            f"| ZeroSimFP={g['test_zero_sim_fp_rate']:.4f} "
            f"| ECE(raw->T={c['fitted_temperature']:.2f})={c['raw_macro_ece']:.4f}->{c['scaled_macro_ece']:.4f}"
        )


if __name__ == "__main__":
    main()

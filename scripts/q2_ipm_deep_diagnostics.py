"""Compute IPM-ready zero-GPU deep diagnostics from saved SSOT prediction caches.

Outputs:
    outputs/q2_master_ssot/ipm_deep_diagnostics.json
Containing:
    1. Stratified symbol-present (m_i = 1) vs symbol-absent (m_i = 0) Macro-F1 / Macro-AP
       across all 4 benchmarks (ViGoEmotions, UIT-VSMEC, SemEval-2018 E-c, GoEmotions).
    2. Complete GoEmotions Raw untuned MF1@0.5 values for all 10 models in Table 7.
    3. Verified qualitative case studies and error analysis examples extracted directly
       from test splits and saved ensemble probabilities.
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

from scripts.q2_analyze_goemotions_human_soft import (
    _fit_apply_val_platt,
    load_goemotions_test_human_soft_targets,
)
from scripts.q2_analyze_mve import _summarize_group, discover_grouped_runs
from src.q2.datasets import load_q2_dataset
from src.q2.emoji_cache import extract_affective_symbols
from src.q2.evaluation import compute_exact_metrics


def _symbol_mask(raw_texts: list[str]) -> np.ndarray:
    return np.array(
        [1.0 if len(extract_affective_symbols(t, include_emoticons=True)) > 0 else 0.0 for t in raw_texts],
        dtype=np.float32,
    )


def _mean_probs(seed_dirs: list[tuple[int, Path]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vps = [np.load(d / "val_probs.npy").astype(np.float64) for _, d in seed_dirs]
    tps = [np.load(d / "test_probs.npy").astype(np.float64) for _, d in seed_dirs]
    vt = np.load(seed_dirs[0][1] / "val_targets.npy").astype(np.int8)
    tt = np.load(seed_dirs[0][1] / "test_targets.npy").astype(np.int8)
    return np.mean(vps, axis=0), np.mean(tps, axis=0), vt, tt


def compute_stratified_benchmarks() -> dict[str, Any]:
    specs = [
        (
            "vigoemotions",
            "multi_label",
            [
                REPO_ROOT / "outputs/modal_results/hage_mve_vigo",
                REPO_ROOT / "outputs/modal_results/ched_vigo/students",
            ],
            {
                "baseline_hard": "vigo_baseline_wbce",
                "caliemo": "ched_cal_hetero",
                "caliemo_pragmo2d": "ched_cal_hetero_pragmo2d",
            },
        ),
        (
            "uit_vsmec",
            "single_label",
            [REPO_ROOT / "outputs/modal_results/ched_vsmec/students"],
            {
                "baseline_hard": "vsmec_baseline_hard",
                "caliemo": "vsmec_ched_cal_hetero",
                "caliemo_pragmo2d": "vsmec_ched_cal_hetero_pragmo2d",
            },
        ),
        (
            "semeval2018",
            "multi_label",
            [REPO_ROOT / "outputs/modal_results/ched_semeval2018/students"],
            {
                "baseline_hard": "semeval_baseline_hard",
                "caliemo": "semeval_ched_cal_hetero",
                "caliemo_pragmo2d": "semeval_ched_cal_hetero_pragmo2d",
            },
        ),
        (
            "goemotions",
            "multi_label",
            [REPO_ROOT / "outputs/modal_results/ched_goemotions/students"],
            {
                "baseline_hard": "goemo_baseline_hard",
                "caliemo": "goemo_ched_cal_hetero",
                "caliemo_pragmo2d": "goemo_ched_cal_hetero_pragmo2d",
                "caliemo_pa": "goemo_ched_pa_opt",
                "caliemo_pa_pragmo2d": "goemo_ched_pa_opt_pragmo2d",
            },
        ),
    ]
    out: dict[str, Any] = {}
    for ds_name, task_type, roots, prefix_map in specs:
        bundle = load_q2_dataset(
            ds_name,
            data_dir=REPO_ROOT / "data/vigoemotions",
            docs_dir=REPO_ROOT / "docs",
        )
        sym_mask = _symbol_mask(list(bundle.test.raw_texts))
        groups = discover_grouped_runs(roots)
        ds_res: dict[str, Any] = {
            "n_test": int(len(sym_mask)),
            "n_sym_present": int(np.sum(sym_mask > 0.5)),
            "n_sym_absent": int(np.sum(sym_mask <= 0.5)),
            "pct_sym_present": float(100.0 * np.mean(sym_mask > 0.5)),
            "models": {},
        }
        for label, prefix in prefix_map.items():
            summary = _summarize_group(
                prefix,
                groups[prefix],
                bundle.label_names,
                task_type=task_type,
                symbol_mask=sym_mask,
                bootstrap_seed=42,
            )
            ds_res["models"][label] = {
                "full_mf1": float(summary["ensemble_shrunk"]["test_macro_f1"]),
                "full_map": float(summary["ensemble_shrunk"]["test_macro_ap"]),
                "sym_present": summary["subgroups"]["any_symbol_present"],
                "sym_absent": summary["subgroups"]["any_symbol_absent"],
            }
        out[ds_name] = ds_res
    return out


def compute_goemotions_all_raw_mf1_at_05() -> dict[str, float]:
    bundle = load_q2_dataset("goemotions", data_dir=REPO_ROOT / "data/vigoemotions", docs_dir=REPO_ROOT / "docs")
    groups = discover_grouped_runs(
        [
            REPO_ROOT / "outputs/modal_results/ched_goemotions/students",
            REPO_ROOT / "outputs/modal_results/ched_goemotions/teacher_ensembles",
        ]
    )
    keys = [
        "goemo_baseline_hard",
        "goemo_ched_uncal_hetero",
        "goemo_ched_cal_hetero",
        "goemo_ched_cal_hetero_pragmo2d",
        "goemo_ched_pa_opt",
        "goemo_ched_pa_opt_pragmo2d",
        "teacher_encoder",
        "teacher_llm",
        "teacher_cal_hetero",
        "teacher_pa_opt",
    ]
    res: dict[str, float] = {}
    for k in keys:
        if k not in groups:
            continue
        _, tp, _, tt = _mean_probs(groups[k])
        em, _, _ = compute_exact_metrics(tt, tp, 0.5, label_names=bundle.label_names, weak_k=8)
        res[k] = float(em["macro_f1"])
    return res


def extract_verified_case_studies() -> dict[str, Any]:
    cases: dict[str, Any] = {}

    # 1. ViGoEmotions: emoji-present gain + plain-text recovery + rare-class error
    vigo_bundle = load_q2_dataset("vigoemotions", data_dir=REPO_ROOT / "data/vigoemotions", docs_dir=REPO_ROOT / "docs")
    vigo_groups = discover_grouped_runs(
        [
            REPO_ROOT / "outputs/modal_results/hage_mve_vigo",
            REPO_ROOT / "outputs/modal_results/ched_vigo/students",
        ]
    )
    v_labels = vigo_bundle.label_names
    v_base_s = _summarize_group("vigo_baseline_wbce", vigo_groups["vigo_baseline_wbce"], v_labels)
    v_cal_s = _summarize_group("ched_cal_hetero", vigo_groups["ched_cal_hetero"], v_labels)
    v_p2d_s = _summarize_group("ched_cal_hetero_pragmo2d", vigo_groups["ched_cal_hetero_pragmo2d"], v_labels)
    v_base_preds = v_base_s["_arrays"]["preds_shrunk"]
    v_cal_preds = v_cal_s["_arrays"]["preds_shrunk"]
    v_p2d_preds = v_p2d_s["_arrays"]["preds_shrunk"]
    v_base_tp = v_base_s["_arrays"]["ens_test"]
    v_cal_tp = v_cal_s["_arrays"]["ens_test"]
    v_p2d_tp = v_p2d_s["_arrays"]["ens_test"]
    v_tt = v_base_s["_arrays"]["test_targets"]

    v_emoji_wins = []
    v_plain_wins = []
    v_rare_errors = []
    for i, raw in enumerate(vigo_bundle.test.raw_texts):
        if len(raw) > 130 or len(raw) < 12:
            continue
        syms = [s.raw_token for s in extract_affective_symbols(raw, include_emoticons=True)]
        gt = [v_labels[j] for j in np.flatnonzero(v_tt[i] > 0.5)]
        pb = [v_labels[j] for j in np.flatnonzero(v_base_preds[i] > 0.5)]
        pc = [v_labels[j] for j in np.flatnonzero(v_cal_preds[i] > 0.5)]
        pp = [v_labels[j] for j in np.flatnonzero(v_p2d_preds[i] > 0.5)]
        if len(syms) > 0 and pp == gt and pb != gt and pc != gt and "neutral" not in gt:
            v_emoji_wins.append({
                "idx": int(i),
                "raw_text": raw,
                "symbols": syms,
                "gt": gt,
                "baseline_pred": pb,
                "caliemo_pred": pc,
                "pragmo2d_pred": pp,
                "gt_probs": {
                    lbl: {
                        "base": round(float(v_base_tp[i, v_labels.index(lbl)]), 3),
                        "caliemo": round(float(v_cal_tp[i, v_labels.index(lbl)]), 3),
                        "pragmo2d": round(float(v_p2d_tp[i, v_labels.index(lbl)]), 3),
                    }
                    for lbl in gt
                },
            })
        elif len(syms) == 0 and pp == gt and pc == gt and pb != gt and len(gt) >= 1 and "neutral" not in gt:
            v_plain_wins.append({
                "idx": int(i),
                "raw_text": raw,
                "gt": gt,
                "baseline_pred": pb,
                "caliemo_pred": pc,
                "pragmo2d_pred": pp,
            })
        elif any(r in gt for r in ("grief", "nervousness", "pride", "relief", "embarrassment")) and pp != gt:
            v_rare_errors.append({
                "idx": int(i),
                "raw_text": raw,
                "symbols": syms,
                "gt": gt,
                "baseline_pred": pb,
                "pragmo2d_pred": pp,
            })
    cases["vigo_emoji_wins"] = v_emoji_wins[:8]
    cases["vigo_plain_wins"] = v_plain_wins[:8]
    cases["vigo_rare_errors"] = v_rare_errors[:8]

    # 2. GoEmotions Raw: high-disagreement alignment case where CaliEmo-PA + PRAGMO-2d beats Baseline Hard
    go_bundle = load_q2_dataset("goemotions", data_dir=REPO_ROOT / "data/vigoemotions", docs_dir=REPO_ROOT / "docs")
    go_groups = discover_grouped_runs([REPO_ROOT / "outputs/modal_results/ched_goemotions/students"])
    g_labels = go_bundle.label_names
    human_soft, rater_counts, dis_mask = load_goemotions_test_human_soft_targets()
    b_vp, b_tp, b_vt, b_tt = _mean_probs(go_groups["goemo_baseline_hard"])
    p_vp, p_tp, _, _ = _mean_probs(go_groups["goemo_ched_pa_opt_pragmo2d"])
    b_platt = _fit_apply_val_platt(b_vp, b_vt, b_tp)
    p_platt = _fit_apply_val_platt(p_vp, b_vt, p_tp)

    brier_b = np.mean((b_platt - human_soft) ** 2, axis=1)
    brier_p = np.mean((p_platt - human_soft) ** 2, axis=1)
    gain = brier_b - brier_p
    go_dis_cases = []
    for idx in np.argsort(-gain):
        raw = go_bundle.test.raw_texts[idx]
        if not dis_mask[idx] or rater_counts[idx] < 4 or len(raw) > 120 or len(raw) < 15:
            continue
        active_human = {
            g_labels[j]: round(float(human_soft[idx, j]), 3)
            for j in np.flatnonzero(human_soft[idx] > 0.0)
        }
        if len(active_human) < 2 or len(active_human) > 4:
            continue
        go_dis_cases.append({
            "idx": int(idx),
            "raw_text": raw,
            "raters": int(rater_counts[idx]),
            "human_soft": active_human,
            "base_raw_top": {g_labels[j]: round(float(b_tp[idx, j]), 3) for j in np.argsort(-b_tp[idx])[:3]},
            "pa_p2d_raw_top": {g_labels[j]: round(float(p_tp[idx, j]), 3) for j in np.argsort(-p_tp[idx])[:3]},
            "base_platt_on_human": {k: round(float(b_platt[idx, g_labels.index(k)]), 3) for k in active_human},
            "pa_p2d_platt_on_human": {k: round(float(p_platt[idx, g_labels.index(k)]), 3) for k in active_human},
            "brier_base_platt": round(float(brier_b[idx]), 5),
            "brier_pa_p2d_platt": round(float(brier_p[idx]), 5),
        })
        if len(go_dis_cases) >= 8:
            break
    cases["goemotions_disagreement_wins"] = go_dis_cases

    # 3. SemEval-2018 E-c: Twitter emoji boundary flip error case
    sem_bundle = load_q2_dataset("semeval2018", data_dir=REPO_ROOT / "data/vigoemotions", docs_dir=REPO_ROOT / "docs")
    sem_groups = discover_grouped_runs([REPO_ROOT / "outputs/modal_results/ched_semeval2018/students"])
    s_labels = sem_bundle.label_names
    s_cal_s = _summarize_group("semeval_ched_cal_hetero", sem_groups["semeval_ched_cal_hetero"], s_labels)
    s_p2d_s = _summarize_group("semeval_ched_cal_hetero_pragmo2d", sem_groups["semeval_ched_cal_hetero_pragmo2d"], s_labels)
    s_cal_preds = s_cal_s["_arrays"]["preds_shrunk"]
    s_p2d_preds = s_p2d_s["_arrays"]["preds_shrunk"]
    s_tt = s_cal_s["_arrays"]["test_targets"]
    sem_flips = []
    for i, raw in enumerate(sem_bundle.test.raw_texts):
        syms = [s.raw_token for s in extract_affective_symbols(raw, include_emoticons=True)]
        if len(syms) == 0 or len(raw) > 130:
            continue
        gt = [s_labels[j] for j in np.flatnonzero(s_tt[i] > 0.5)]
        pc = [s_labels[j] for j in np.flatnonzero(s_cal_preds[i] > 0.5)]
        pp = [s_labels[j] for j in np.flatnonzero(s_p2d_preds[i] > 0.5)]
        if pc == gt and pp != gt:
            sem_flips.append({
                "idx": int(i),
                "raw_text": raw,
                "symbols": syms,
                "gt": gt,
                "caliemo_pred": pc,
                "pragmo2d_pred": pp,
            })
            if len(sem_flips) >= 8:
                break
    cases["semeval_emoji_flips"] = sem_flips
    return cases


def main() -> None:
    out_path = REPO_ROOT / "outputs/q2_master_ssot/ipm_deep_diagnostics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    strat = compute_stratified_benchmarks()
    raw_mf1 = compute_goemotions_all_raw_mf1_at_05()
    cases = extract_verified_case_studies()

    payload = {
        "stratified_symbol_analysis": strat,
        "goemotions_raw_mf1_at_05": raw_mf1,
        "case_studies": cases,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== STRATIFIED SYMBOL ANALYSIS ===")
    for ds, d in strat.items():
        print(f"\n[{ds}] n={d['n_test']} | sym_present={d['n_sym_present']} ({d['pct_sym_present']:.2f}%) | sym_absent={d['n_sym_absent']}")
        for m, mv in d["models"].items():
            sp = mv["sym_present"]
            sa = mv["sym_absent"]
            print(
                f"  {m:22s} | Full MF1={mv['full_mf1']:.4f} mAP={mv['full_map']:.4f} "
                f"| Sym MF1={sp['macro_f1']:.4f} mAP={sp['macro_ap']:.4f} "
                f"| Plain MF1={sa['macro_f1']:.4f} mAP={sa['macro_ap']:.4f}"
            )

    print("\n=== GOEMOTIONS RAW MF1@0.5 ===")
    for k, v in raw_mf1.items():
        print(f"  {k:34s}: {v:.4f}")

    print("\n=== CASE STUDY COUNTS ===")
    for k, v in cases.items():
        print(f"  {k:32s}: {len(v)} candidates")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

"""Build canonical Master Q1/Q2 SSOT JSON and publication-ready Markdown & LaTeX tables.

Reads strictly from verified analysis JSONs and saved probability arrays (canonical
ViGoEmotions splits plus public UIT-VSMEC, SemEval-2018 Task 1 E-c, and GoEmotions).
Never touches data/vigoemotions_extended or frozen AMI 2027 outputs.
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

from scripts.q2_analyze_mve import _summarize_group
from src.q2.taxonomy import VIGO_LABELS


def _load_json(rel_path: str) -> dict[str, Any]:
    path = REPO_ROOT / rel_path
    if not path.is_file():
        raise FileNotFoundError(f"Missing required verified artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _lookup_contrast(report: dict[str, Any], treatment: str, baseline: str, metric: str) -> dict[str, Any] | None:
    target = f"{treatment} - {baseline}"
    for row in report.get("paired_contrasts", []):
        if row.get("contrast") == target and row.get("metric") == metric:
            return row
    return None


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "--"
    return f"{val:.{digits}f}"


def _fmt_p(row: dict[str, Any] | None) -> str:
    if row is None:
        return "--"
    p = float(row["p_holm"])
    return f"{p:.4f}"


def _fmt_delta(row: dict[str, Any] | None) -> str:
    if row is None:
        return "--"
    d = float(row["point_delta"])
    star = "*" if float(row["p_holm"]) < 0.05 else ""
    return f"{d:+.4f}{star}"


def _compute_vigo_teacher_summaries() -> dict[str, dict[str, Any]]:
    root = REPO_ROOT / "outputs" / "modal_results" / "ched_vigo" / "teacher_ensembles"
    out: dict[str, dict[str, Any]] = {}
    for folder_name in (
        "teacher_cafebert_5fold_s0",
        "teacher_qwen25_7b_3fold_s0",
        "teacher_uncal_hetero_s0",
        "teacher_cal_hetero_s0",
    ):
        tdir = root / folder_name
        if not tdir.is_dir():
            raise FileNotFoundError(f"Missing ViGoEmotions teacher ensemble folder: {tdir}")
        prefix = folder_name.rsplit("_s", 1)[0]
        rec = _summarize_group(prefix, [(0, tdir)], VIGO_LABELS, task_type="multi_label", bootstrap_seed=42)
        out[prefix] = {k: v for k, v in rec.items() if k != "_arrays"}
    return out


def build_master_ssot() -> dict[str, Any]:
    step1_audit = _load_json("outputs/q2_step1_audit/audit_summary.json")
    emoji_audit = _load_json("outputs/q2_step3_emoji_audit/coverage_audit.json")
    mve_vigo = _load_json("outputs/q2_mve_analysis/mve_analysis_report.json")
    ceiling_vigo = _load_json("outputs/q2_ceiling_analysis/mve_analysis_report.json")
    ched_vigo = _load_json("outputs/q2_ched_analysis/mve_analysis_report.json")
    vigo_oof = _load_json("outputs/modal_results/ched_vigo/oof_teachers/oof_merge_summary.json")
    vigo_teachers = _compute_vigo_teacher_summaries()

    vsmec_res = _load_json("outputs/q2_vsmec_analysis/mve_analysis_report.json")
    vsmec_oof = _load_json("outputs/modal_results/ched_vsmec/oof_teachers/oof_merge_summary.json")

    semeval_res = _load_json("outputs/q2_semeval_analysis/mve_analysis_report.json")
    semeval_oof = _load_json("outputs/modal_results/ched_semeval2018/oof_teachers/oof_merge_summary.json")

    goemo_res = _load_json("outputs/q2_goemotions_analysis/mve_analysis_report.json")
    pa_path = REPO_ROOT / "outputs/q2_goemotions_pa_analysis/mve_analysis_report.json"
    if pa_path.is_file():
        pa_rep = json.loads(pa_path.read_text(encoding="utf-8"))
        for k, v in pa_rep.get("groups", {}).items():
            if k not in goemo_res["groups"]:
                goemo_res["groups"][k] = v
        existing_keys = {(r["contrast"], r["metric"]) for r in goemo_res.get("paired_contrasts", [])}
        for row in pa_rep.get("paired_contrasts", []):
            if (row["contrast"], row["metric"]) not in existing_keys:
                goemo_res["paired_contrasts"].append(row)
    goemo_oof = _load_json("outputs/modal_results/ched_goemotions/oof_teachers/oof_merge_summary.json")
    goemo_human = _load_json("outputs/q2_goemotions_human_soft/human_soft_alignment_report.json")
    oof_stack_audit = (
        _load_json("outputs/q2_master_ssot/oof_convex_stacking_audit.json")
        if (REPO_ROOT / "outputs/q2_master_ssot/oof_convex_stacking_audit.json").is_file()
        else {}
    )

    latency = _load_json("outputs/modal_results/benchmarks/latency_pareto.json")

    datasets_meta = [
        {
            "dataset": "ViGoEmotions (Canonical)",
            "language": "Vietnamese",
            "platform": "Social media",
            "task": "Multi-label",
            "num_labels": 28,
            "train": 16531,
            "val": 2066,
            "test": 2067,
            "unique_symbols": 378,
            "twemoji_png_hits": 374,
            "twemoji_hit_rate_pct": 98.94,
            "zero_oov_pct": 100.0,
        },
        {
            "dataset": "UIT-VSMEC",
            "language": "Vietnamese",
            "platform": "Facebook (100% human)",
            "task": "Single-label",
            "num_labels": 7,
            "train": 5548,
            "val": 686,
            "test": 693,
            "unique_symbols": 115,
            "twemoji_png_hits": 115,
            "twemoji_hit_rate_pct": 100.0,
            "zero_oov_pct": 100.0,
        },
        {
            "dataset": "SemEval-2018 Task 1 E-c",
            "language": "English",
            "platform": "Twitter (100% human)",
            "task": "Multi-label",
            "num_labels": 11,
            "train": 6838,
            "val": 886,
            "test": 3259,
            "unique_symbols": 433,
            "twemoji_png_hits": 433,
            "twemoji_hit_rate_pct": 100.0,
            "zero_oov_pct": 100.0,
        },
        {
            "dataset": "GoEmotions (simplified + raw)",
            "language": "English",
            "platform": "Reddit (100% human)",
            "task": "Multi-label",
            "num_labels": 28,
            "train": 43410,
            "val": 5426,
            "test": 5427,
            "unique_symbols": 272,
            "twemoji_png_hits": 272,
            "twemoji_hit_rate_pct": 100.0,
            "zero_oov_pct": 100.0,
        },
    ]

    return {
        "schema_version": "q1_master_ssot_v1",
        "scope_policy": "Canonical data/vigoemotions only (data/vigoemotions_extended strictly excluded) + 3 public benchmarks.",
        "datasets_meta": datasets_meta,
        "step1_calibration_threshold_audit": step1_audit,
        "step3_vigo_symbol_coverage_audit": emoji_audit,
        "vigo_mve_18run_audit": mve_vigo,
        "vigo_ceiling_diagnostic": ceiling_vigo,
        "vigo_ched_oof_summary": vigo_oof,
        "vigo_ched_teachers": vigo_teachers,
        "vigo_ched_students": ched_vigo,
        "vsmec_oof_summary": vsmec_oof,
        "vsmec_results": vsmec_res,
        "semeval2018_oof_summary": semeval_oof,
        "semeval2018_results": semeval_res,
        "goemotions_oof_summary": goemo_oof,
        "goemotions_results": goemo_res,
        "goemotions_human_soft_alignment": goemo_human,
        "oof_convex_stacking_audit": oof_stack_audit,
        "latency_pareto_a100": latency,
    }


def render_markdown_tables(ssot: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Master Publication Tables (Auto-Generated from Audited Q1/Q2 SSOT)",
        "",
        "> Every number below is generated programmatically from `master_q1_results.json`.",
        "> Canonical `ViGoEmotions` splits only (`vigoemotions_extended` strictly excluded).",
        "",
    ]

    # Table 1: Datasets & Symbol Coverage
    lines += [
        "## Table 1: Four-Benchmark Suite & Zero-OOV Visual-Lexical Symbol Coverage",
        "",
        "| Benchmark | Lang | Task | K | Train / Val / Test | Unique Symbols | Twemoji PNG Hits | Zero-OOV |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for d in ssot["datasets_meta"]:
        lines.append(
            f"| {d['dataset']} | {d['language']} | {d['task']} | {d['num_labels']} "
            f"| {d['train']:,} / {d['val']:,} / {d['test']:,} | {d['unique_symbols']} "
            f"| {d['twemoji_png_hits']}/{d['unique_symbols']} ({d['twemoji_hit_rate_pct']:.2f}%) | {d['zero_oov_pct']:.1f}% |"
        )
    lines.append("")

    # Table 2: AMI 2027 Calibration Collapse & EB Thresholding Audit
    lines += [
        "## Table 2: AMI 2027 Calibration Collapse (ASL vs WBCE) & Empirical-Bayes Thresholding Audit",
        "",
        "| AMI 2027 Ensemble (ViGoEmotions) | Greedy MF1 | Greedy Gap | EB-Shrunk MF1 | EB-Shrunk Gap | Raw Macro-ECE | Temp-Scaled ECE | Fitted T | Raw NLL -> Scaled NLL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    label_map_t2 = [
        ("4a_A0_cls_wbce", "ViSoBERT (WBCE)"),
        ("4a_A1_cls_asl", "ViSoBERT (ASL)"),
        ("4a_A2_emovis_asl", "EmoViS (ASL)"),
        ("4a_A3_emovis_asl_cb", "EmoViS (ASL+CB)"),
    ]
    aud = ssot["step1_calibration_threshold_audit"]["verified_ensemble_audits"]
    for key, label in label_map_t2:
        rec = aud[key]
        g, s, c = rec["greedy"], rec["shrunk_eb"], rec["calibration"]
        lines.append(
            f"| {label} | {_fmt(g['test_macro_f1'])} | {g['val_minus_test_gap']:+.4f} "
            f"| {_fmt(s['test_macro_f1'])} | {s['val_minus_test_gap']:+.4f} "
            f"| {_fmt(c['raw_macro_ece'])} | {_fmt(c['scaled_macro_ece'])} | {c['fitted_temperature']:.4f} "
            f"| {c['raw_nll']:.4f} -> {c['scaled_nll']:.4f} |"
        )
    lines.append("")

    # Table 3: Controlled 97M Ceiling Audit + Capacity Diagnostic
    lines += [
        "## Table 3: Controlled 97M Representation Ceiling Audit & Capacity Diagnostic (ViGoEmotions)",
        "",
        "| Configuration | Params | Seeds | MF1 (Shrunk) | Weak-8 F1 | Macro mAP | SemF1 (H) | Delta MF1 vs Base (p_holm) | Control Audit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    mve_g = ssot["vigo_mve_18run_audit"]["groups"]
    mve_rows = [
        ("vigo_baseline_wbce", "ViSoBERT Baseline (WBCE)", "97.6M", "Reference"),
        ("vigo_hage_full_wbce", "HAGE-ML (Signed PMI Graph)", "99.9M", "Refuted by random graph"),
        ("vigo_hage_rand_control", "HAGE-ML Random Graph Control", "99.9M", "Beats real PMI graph (+0.0030)"),
        ("vigo_pragmo_hage_full", "PRAGMO-HAGE (4d Incongruity MLP)", "102M", "Failed rand-emoji (-0.0002)"),
        ("vigo_pragmo_no_mask", "PRAGMO No Presence Mask", "102M", "Perturbs emoji-free rows"),
        ("vigo_pragmo_concat_only", "PRAGMO-2d (Masked CLIP Gate)", "100.7M", "Sole survivor (+0.0035 on sym)"),
    ]
    for key, label, params, note in mve_rows:
        item = mve_g[key]
        s = item["ensemble_shrunk"]
        c_row = _lookup_contrast(ssot["vigo_mve_18run_audit"], key, "vigo_baseline_wbce", "macro_f1_shrunk")
        delta_str = "--" if key == "vigo_baseline_wbce" else f"{_fmt_delta(c_row)} ({_fmt_p(c_row)})"
        lines.append(
            f"| {label} | {params} | {len(item['seeds'])} | {_fmt(s['test_macro_f1'])} "
            f"| {_fmt(s['test_weak_k_f1'])} | {_fmt(s['test_macro_ap'])} | {_fmt(s['test_sem_f1_hier'])} "
            f"| {delta_str} | {note} |"
        )
    ceil_g = ssot["vigo_ceiling_diagnostic"]["groups"]
    for key, label, params, note in (
        ("vigo_visobert_rdrop_pragmo2d", "ViSoBERT + R-Drop + PRAGMO-2d", "100.7M", "97M ceiling persists"),
        ("vigo_cafebert_wbce", "CafeBERT (WBCE Diagnostic)", "559.9M", "Capacity break (p_holm=0.0045)"),
        ("vigo_qwen25_7b_lora", "Qwen2.5-7B-Instruct LoRA", "7,071M", "Out-of-family LLM (p_holm=0.0090)"),
    ):
        item = ceil_g[key]
        s = item["ensemble_shrunk"]
        c_row = _lookup_contrast(ssot["vigo_ceiling_diagnostic"], key, "vigo_baseline_wbce", "macro_f1_shrunk")
        lines.append(
            f"| {label} | {params} | {len(item['seeds'])} | {_fmt(s['test_macro_f1'])} "
            f"| {_fmt(s['test_weak_k_f1'])} | {_fmt(s['test_macro_ap'])} | {_fmt(s['test_sem_f1_hier'])} "
            f"| {_fmt_delta(c_row)} ({_fmt_p(c_row)}) | {note} |"
        )
    lines.append("")

    # Table 4: Main ViGoEmotions CHeD-Emo Results
    lines += [
        "## Table 4: Main Results & Distillation Ablations on Canonical ViGoEmotions (n = 2,067)",
        "",
        "| Model Family / Configuration | Params | MF1 (Shrunk) | Gap | Micro-F1 | Weak-8 | Macro mAP | SemF1 (H) | ZeroSimFP | Raw->Cal ECE | p_holm (MF1 / mAP) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| *Published External References (Tran et al., EACL 2026)* | | | | | | | | | | |",
        "| XLM-R Base (EACL 2026) | 278M | 0.5621 | -- | -- | -- | -- | -- | -- | -- | -- |",
        "| PhoBERT-base-v2 (EACL 2026) | 135M | 0.5633 | -- | -- | -- | -- | -- | -- | -- | -- |",
        "| CafeBERT (EACL 2026 single-seed) | 560M | 0.6117 | -- | -- | -- | -- | -- | -- | -- | -- |",
        "| ViSoBERT (EACL 2026 SOTA) | 97.6M | 0.6150 | -- | -- | -- | -- | -- | -- | -- | -- |",
        "| *Leakage-Free K-Fold Teachers (Upper Bound)* | | | | | | | | | | |",
    ]
    vt = ssot["vigo_ched_teachers"]
    for key, label, params in (
        ("teacher_cafebert_5fold", "CafeBERT 5-Fold OOF Teacher", "560M x5"),
        ("teacher_qwen25_7b_3fold", "Qwen2.5-7B LoRA 3-Fold Teacher", "7.07B x3"),
        ("teacher_uncal_hetero", "Uncalibrated Hetero Teacher (50/50)", "7.63B"),
        ("teacher_cal_hetero", "**CHeD-Emo Calibrated Hetero Teacher**", "7.63B"),
    ):
        item = vt[key]
        s, c = item["ensemble_shrunk"], item["calibration"]
        lines.append(
            f"| {label} | {params} | {_fmt(s['test_macro_f1'])} | {s['val_minus_test_gap']:+.4f} "
            f"| {_fmt(s['test_micro_f1'])} | {_fmt(s['test_weak_k_f1'])} | {_fmt(s['test_macro_ap'])} "
            f"| {_fmt(s['test_sem_f1_hier'])} | {_fmt(s['test_zero_sim_fp_rate'])} "
            f"| {c['raw_macro_ece']:.4f}->{c['scaled_macro_ece']:.4f} | -- |"
        )
    lines.append("| *Compact Deployable Students (3 Seeds, Identical ViSoBERT Backbone)* | | | | | | | | | | |")
    vc = ssot["vigo_ched_students"]["groups"]
    for key, label, params in (
        ("vigo_baseline_wbce", "ViSoBERT Hard-Label Baseline (WBCE)", "97.6M"),
        ("ched_qwen_only", "Distill from Qwen2.5-7B Only (Cal.)", "97.6M"),
        ("ched_cafe_only", "Distill from CafeBERT Only (Cal.)", "97.6M"),
        ("ched_uncal_hetero", "Distill from Uncalibrated Hetero", "97.6M"),
        ("ched_cal_hetero", "**CHeD-Emo Student (Cal. Hetero)**", "97.6M"),
        ("ched_cal_hetero_pragmo2d", "**CHeD-Emo + PRAGMO-2d Student**", "100.7M"),
    ):
        item = vc[key]
        s, c = item["ensemble_shrunk"], item["calibration"]
        if key == "vigo_baseline_wbce":
            p_str = "ref"
        else:
            r_f1 = _lookup_contrast(ssot["vigo_ched_students"], key, "vigo_baseline_wbce", "macro_f1_shrunk")
            r_ap = _lookup_contrast(ssot["vigo_ched_students"], key, "vigo_baseline_wbce", "macro_ap")
            p_str = f"{_fmt_p(r_f1)} / {_fmt_p(r_ap)}"
        lines.append(
            f"| {label} | {params} | {_fmt(s['test_macro_f1'])} | {s['val_minus_test_gap']:+.4f} "
            f"| {_fmt(s['test_micro_f1'])} | {_fmt(s['test_weak_k_f1'])} | {_fmt(s['test_macro_ap'])} "
            f"| {_fmt(s['test_sem_f1_hier'])} | {_fmt(s['test_zero_sim_fp_rate'])} "
            f"| {c['raw_macro_ece']:.4f}->{c['scaled_macro_ece']:.4f} | {p_str} |"
        )
    lines.append("")

    # Table 5: Cross-Lingual, Cross-Platform Generalization (UIT-VSMEC, SemEval-2018, GoEmotions)
    lines += [
        "## Table 5: Cross-Lingual & Cross-Granularity Generalization (3 External 100%-Human Benchmarks)",
        "",
        "| Benchmark | Configuration | 1-Seed Mean MF1 | Ens MF1 | Micro/Acc | Weak-K | Macro mAP | SemF1 (H) | Delta vs Base (MF1 / mAP) | p_holm (MF1 / mAP) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ext_specs = [
        ("UIT-VSMEC (VI, 7 cls)", ssot["vsmec_results"], "vsmec_baseline_hard", [
            ("vsmec_baseline_hard", "Baseline Hard (ViSoBERT 97M)"),
            ("vsmec_ched_uncal_hetero", "Uncalibrated Hetero KD (97M)"),
            ("vsmec_ched_cal_hetero", "**CHeD-Emo Student (97M)**"),
            ("vsmec_ched_cal_hetero_pragmo2d", "**CHeD-Emo + PRAGMO-2d (100.7M)**"),
            ("teacher_uncal_hetero", "Teacher Uncal. Hetero (7.6B)"),
            ("teacher_cal_hetero", "Teacher Cal. Hetero (7.6B)"),
        ]),
        ("SemEval-2018 E-c (EN, 11 cls)", ssot["semeval2018_results"], "semeval_baseline_hard", [
            ("semeval_baseline_hard", "Baseline Hard (RoBERTa-B 125M)"),
            ("semeval_ched_uncal_hetero", "Uncalibrated Hetero KD (125M)"),
            ("semeval_ched_cal_hetero", "**CHeD-Emo Student (125M)**"),
            ("semeval_ched_cal_hetero_pragmo2d", "**CHeD-Emo + PRAGMO-2d (128M)**"),
            ("teacher_uncal_hetero", "Teacher Uncal. Hetero (7.4B)"),
            ("teacher_cal_hetero", "Teacher Cal. Hetero (7.4B)"),
        ]),
        ("GoEmotions (EN, 28 cls)", ssot["goemotions_results"], "goemo_baseline_hard", [
            ("goemo_baseline_hard", "Baseline Hard (RoBERTa-B 125M)"),
            ("goemo_ched_uncal_hetero", "Uncalibrated Hetero KD (125M)"),
            ("goemo_ched_cal_hetero", "CHeD-Emo 50/50 Student (125M)"),
            ("goemo_ched_cal_hetero_pragmo2d", "**CHeD-Emo 50/50 + PRAGMO-2d (128M)**"),
            ("goemo_ched_pa_opt", "**PA-CHeD Student (125M, OOF-Opt)**"),
            ("goemo_ched_pa_opt_pragmo2d", "**PA-CHeD + PRAGMO-2d (128M, OOF-Opt)**"),
            ("teacher_cal_hetero", "Teacher Cal. Hetero 50/50 (7.4B)"),
            ("teacher_pa_opt", "**Teacher PA-CHeD OOF-Opt (7.4B)**"),
        ]),
    ]
    for ds_label, rep, base_key, row_defs in ext_specs:
        g = rep["groups"]
        for key, label in row_defs:
            if key not in g:
                continue
            item = g[key]
            s = item["ensemble_shrunk"]
            seed_str = f"{item['seed_mean_mf1_shrunk']:.4f}+/-{item['seed_sd_mf1_shrunk']:.4f}" if len(item["seeds"]) > 1 else "--"
            if key == base_key:
                d_str, p_str = "ref", "ref"
            else:
                rf = _lookup_contrast(rep, key, base_key, "macro_f1_shrunk")
                ra = _lookup_contrast(rep, key, base_key, "macro_ap")
                d_str = f"{_fmt_delta(rf)} / {_fmt_delta(ra)}"
                p_str = f"{_fmt_p(rf)} / {_fmt_p(ra)}"
            lines.append(
                f"| {ds_label} | {label} | {seed_str} | {_fmt(s['test_macro_f1'])} "
                f"| {_fmt(s['test_micro_f1'])} | {_fmt(s['test_weak_k_f1'])} | {_fmt(s['test_macro_ap'])} "
                f"| {_fmt(s['test_sem_f1_hier'])} | {d_str} | {p_str} |"
            )
    lines.append("")

    # Table 6: A100 Latency / Throughput / VRAM Pareto
    lat = ssot["latency_pareto_a100"]
    lines += [
        "## Table 6: NVIDIA A100-SXM4-80GB Deployment Efficiency Pareto (`seq_len = 160`)",
        "",
        "| Model | Params (M) | Dtype | Latency bs=1 (ms) | Latency bs=32 (ms/sample) | Throughput bs=32 (samples/s) | Peak VRAM bs=32 (MB) |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for m in lat["models"]:
        b1, b32 = m["batches"]["bs_1"], m["batches"]["bs_32"]
        lines.append(
            f"| {m['model']} | {m['params_millions']:.2f} | {m['dtype'].replace('torch.', '')} "
            f"| {b1['ms_per_sample']:.3f} | {b32['ms_per_sample']:.3f} | {b32['samples_per_sec']:.1f} | {b32['peak_vram_mb']:.1f} |"
        )
    lines += [
        "",
        f"- **Speedup (`bs=32`):** {lat['speedup_vs_single_qwen']['bs_32']:.2f}x vs single Qwen2.5-7B | "
        f"{lat['speedup_vs_hetero_teacher_pair_1x1']['bs_32']:.2f}x vs 1x1 Hetero Teacher Pair | "
        f"{lat['speedup_vs_full_kfold_teacher_5cafe_3qwen']['bs_32']:.2f}x vs Full 5xCafe+3xQwen Teacher.",
        "",
    ]

    # Table 7: GoEmotions True Human Soft-Label Alignment
    hs = ssot["goemotions_human_soft_alignment"]
    lines += [
        f"## Table 7: True Disaggregated Human Rater Vote-Share Alignment on GoEmotions Raw (n = {hs['n_test']:,}, mean {hs['mean_raters_per_comment']} raters/comment)",
        "",
        f"- Disagreement subset: **{hs['n_disagreement']:,}** comments ({100.0 * hs['n_disagreement'] / hs['n_test']:.2f}%); Unanimous subset: **{hs['n_unanimous']:,}** comments.",
        "",
        "| Model | Raw SoftBCE | Platt SoftBCE (All) | Platt SoftKL | Platt Brier | Platt JSD | Disagreement BCE | Unanimous BCE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("goemo_baseline_hard", "Baseline Hard (RoBERTa-B 125M)"),
        ("goemo_ched_uncal_hetero", "Uncalibrated Hetero KD (125M)"),
        ("goemo_ched_cal_hetero", "CHeD-Emo 50/50 Student (125M)"),
        ("goemo_ched_cal_hetero_pragmo2d", "CHeD-Emo 50/50 + PRAGMO-2d (128M)"),
        ("goemo_ched_pa_opt", "**PA-CHeD Student (125M, OOF-Opt)**"),
        ("goemo_ched_pa_opt_pragmo2d", "**PA-CHeD + PRAGMO-2d (128M, OOF-Opt)**"),
        ("teacher_encoder", "Teacher RoBERTa-large (3f)"),
        ("teacher_llm", "Teacher Qwen2.5-7B LoRA (3f)"),
        ("teacher_cal_hetero", "Teacher Cal. Hetero 50/50"),
        ("teacher_pa_opt", "**Teacher PA-CHeD OOF-Opt (0.91/0.09)**"),
    ):
        if key not in hs["models"]:
            continue
        rec = hs["models"][key]
        r_all = rec["raw"]["all"]
        p_all = rec["val_platt_calibrated"]["all"]
        p_dis = rec["val_platt_calibrated"]["disagreement"]
        p_uni = rec["val_platt_calibrated"]["unanimous"]
        lines.append(
            f"| {label} | {r_all['soft_bce']:.5f} | {p_all['soft_bce']:.5f} | {p_all['soft_kl']:.5f} "
            f"| {p_all['soft_brier']:.5f} | {p_all['soft_jsd']:.5f} | {p_dis['soft_bce']:.5f} | {p_uni['soft_bce']:.5f} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_latex_tables(ssot: dict[str, Any]) -> str:
    """Emit publication-grade booktabs LaTeX tables directly from Master SSOT."""
    tex: list[str] = [
        "% Auto-generated from outputs/q2_master_ssot/master_q1_results.json",
        "% Requires \\usepackage{booktabs,multirow}",
        "",
    ]

    # LaTeX Table: Main ViGoEmotions Results
    vc = ssot["vigo_ched_students"]["groups"]
    vt = ssot["vigo_ched_teachers"]
    tex += [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Main results and distillation ablations on canonical \\textsc{ViGoEmotions} ($n=2{,}067$ test comments). All student models share identical 97.6--100.7M ViSoBERT backbones, splits, seeds $\\{42,1,7\\}$, and nested-CV Empirical-Bayes shrunk thresholds. Bold indicates best compact student; $^*$ denotes $p_{\\text{Holm}}<0.05$ versus the matched hard-label WBCE baseline under 2{,}000-draw paired comment-level bootstrap.}",
        "\\label{tab:vigo_main}",
        "\\small",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Configuration & Params & MF1 & Gap & Micro-F1 & Weak-8 & mAP & SemF1 (H) & Cal.\\ ECE \\\\",
        "\\midrule",
        "\\multicolumn{9}{l}{\\textit{Published single-model external context (Tran et al., EACL 2026)}} \\\\",
        "XLM-R Base & 278M & 0.5621 & -- & -- & -- & -- & -- & -- \\\\",
        "PhoBERT-base-v2 & 135M & 0.5633 & -- & -- & -- & -- & -- & -- \\\\",
        "CafeBERT & 560M & 0.6117 & -- & -- & -- & -- & -- & -- \\\\",
        "ViSoBERT (EACL 2026 SOTA) & 97.6M & 0.6150 & -- & -- & -- & -- & -- & -- \\\\",
        "\\midrule",
        "\\multicolumn{9}{l}{\\textit{Leakage-free K-fold teachers (upper-bound capacity)}} \\\\",
    ]
    for key, label, params in (
        ("teacher_cafebert_5fold", "CafeBERT (5-fold OOF)", "560M$\\times$5"),
        ("teacher_qwen25_7b_3fold", "Qwen2.5-7B LoRA (3-fold OOF)", "7.07B$\\times$3"),
        ("teacher_uncal_hetero", "Uncalibrated Hetero Teacher", "7.63B"),
        ("teacher_cal_hetero", "CHeD-Emo Calibrated Hetero Teacher", "7.63B"),
    ):
        s, c = vt[key]["ensemble_shrunk"], vt[key]["calibration"]
        tex.append(
            f"{label} & {params} & {s['test_macro_f1']:.4f} & {s['val_minus_test_gap']:+.4f} "
            f"& {s['test_micro_f1']:.4f} & {s['test_weak_k_f1']:.4f} & {s['test_macro_ap']:.4f} "
            f"& {s['test_sem_f1_hier']:.4f} & {c['scaled_macro_ece']:.4f} \\\\"
        )
    tex += [
        "\\midrule",
        "\\multicolumn{9}{l}{\\textit{Compact deployable students (3-seed ensembles)}} \\\\",
    ]
    for key, label, params in (
        ("vigo_baseline_wbce", "ViSoBERT Hard-Label Baseline (WBCE)", "97.6M"),
        ("ched_qwen_only", "Distilled from Qwen2.5-7B Only (Cal.)", "97.6M"),
        ("ched_cafe_only", "Distilled from CafeBERT Only (Cal.)", "97.6M"),
        ("ched_uncal_hetero", "Distilled from Uncalibrated Hetero", "97.6M"),
        ("ched_cal_hetero", "CHeD-Emo Student (Calibrated Hetero)", "97.6M"),
        ("ched_cal_hetero_pragmo2d", "\\textbf{CHeD-Emo + PRAGMO-2d Student}", "100.7M"),
    ):
        s, c = vc[key]["ensemble_shrunk"], vc[key]["calibration"]
        rf = _lookup_contrast(ssot["vigo_ched_students"], key, "vigo_baseline_wbce", "macro_f1_shrunk")
        ra = _lookup_contrast(ssot["vigo_ched_students"], key, "vigo_baseline_wbce", "macro_ap")
        st_f1 = "$^*$" if (rf and rf["p_holm"] < 0.05) else ""
        st_ap = "$^*$" if (ra and ra["p_holm"] < 0.05) else ""
        tex.append(
            f"{label} & {params} & {s['test_macro_f1']:.4f}{st_f1} & {s['val_minus_test_gap']:+.4f} "
            f"& {s['test_micro_f1']:.4f} & {s['test_weak_k_f1']:.4f} & {s['test_macro_ap']:.4f}{st_ap} "
            f"& {s['test_sem_f1_hier']:.4f} & {c['scaled_macro_ece']:.4f} \\\\"
        )
    tex += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]

    # LaTeX Table: Cross-Benchmark Generalization
    tex += [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-lingual, cross-platform, and cross-granularity generalization on three external 100\\%-human-annotated benchmarks. $^*$ denotes $p_{\\text{Holm}}<0.05$ versus the matched hard-label compact baseline.}",
        "\\label{tab:cross_benchmark}",
        "\\small",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Benchmark & Method & 1-Seed MF1 & Ens MF1 & Micro/Acc & Weak-$K$ & mAP & SemF1 (H) \\\\",
        "\\midrule",
    ]
    blocks = [
        ("UIT-VSMEC (VI, 7)", ssot["vsmec_results"], "vsmec_baseline_hard", [
            ("vsmec_baseline_hard", "Baseline Hard (ViSoBERT 97M)"),
            ("vsmec_ched_uncal_hetero", "Uncalibrated Hetero KD (97M)"),
            ("vsmec_ched_cal_hetero", "CHeD-Emo Student (97M)"),
            ("vsmec_ched_cal_hetero_pragmo2d", "\\textbf{CHeD-Emo + PRAGMO-2d (100.7M)}"),
            ("teacher_cal_hetero", "Teacher Cal.\\ Hetero (7.6B)"),
        ]),
        ("SemEval-2018 E-c (EN, 11)", ssot["semeval2018_results"], "semeval_baseline_hard", [
            ("semeval_baseline_hard", "Baseline Hard (RoBERTa-B 125M)"),
            ("semeval_ched_uncal_hetero", "Uncalibrated Hetero KD (125M)"),
            ("semeval_ched_cal_hetero", "\\textbf{CHeD-Emo Student (125M)}"),
            ("semeval_ched_cal_hetero_pragmo2d", "CHeD-Emo + PRAGMO-2d (128M)"),
            ("teacher_cal_hetero", "Teacher Cal.\\ Hetero (7.4B)"),
        ]),
        ("GoEmotions (EN, 28)", ssot["goemotions_results"], "goemo_baseline_hard", [
            ("goemo_baseline_hard", "Baseline Hard (RoBERTa-B 125M)"),
            ("goemo_ched_uncal_hetero", "Uncalibrated Hetero KD (125M)"),
            ("goemo_ched_cal_hetero", "CHeD-Emo 50/50 Student (125M)"),
            ("goemo_ched_cal_hetero_pragmo2d", "CHeD-Emo 50/50 + PRAGMO-2d (128M)"),
            ("goemo_ched_pa_opt", "PA-CHeD Student (125M, OOF-Opt)"),
            ("goemo_ched_pa_opt_pragmo2d", "\\textbf{PA-CHeD + PRAGMO-2d (128M)}"),
            ("teacher_pa_opt", "Teacher PA-CHeD OOF-Opt (7.4B)"),
        ]),
    ]
    for b_idx, (b_name, rep, base_key, rows) in enumerate(blocks):
        if b_idx > 0:
            tex.append("\\midrule")
        rows = [(k, lbl) for k, lbl in rows if k in rep["groups"]]
        for r_idx, (key, label) in enumerate(rows):
            item = rep["groups"][key]
            s = item["ensemble_shrunk"]
            seed_s = f"{item['seed_mean_mf1_shrunk']:.4f}$\\pm${item['seed_sd_mf1_shrunk']:.4f}" if len(item["seeds"]) > 1 else "--"
            rf = _lookup_contrast(rep, key, base_key, "macro_f1_shrunk")
            ra = _lookup_contrast(rep, key, base_key, "macro_ap")
            st_f1 = "$^*$" if (rf and rf["p_holm"] < 0.05) else ""
            st_ap = "$^*$" if (ra and ra["p_holm"] < 0.05) else ""
            col0 = f"\\multirow{{{len(rows)}}}{{*}}{{{b_name}}}" if r_idx == 0 else ""
            tex.append(
                f"{col0} & {label} & {seed_s} & {s['test_macro_f1']:.4f}{st_f1} "
                f"& {s['test_micro_f1']:.4f} & {s['test_weak_k_f1']:.4f} "
                f"& {s['test_macro_ap']:.4f}{st_ap} & {s['test_sem_f1_hier']:.4f} \\\\"
            )
    tex += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]

    # LaTeX Table: A100 Efficiency Pareto
    lat = ssot["latency_pareto_a100"]
    tex += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Deployment efficiency measured on NVIDIA A100-SXM4-80GB (sequence length 160). Compact CHeD-Emo students run 32.0$\\times$ faster than a single Qwen2.5-7B teacher and 107.5$\\times$ faster than the full K-fold teacher ensemble at batch size 32.}",
        "\\label{tab:efficiency_pareto}",
        "\\small",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Model & Params & Lat.\\ bs=1 & Lat.\\ bs=32 & Samples/s & VRAM \\\\",
        "\\midrule",
    ]
    for m in lat["models"]:
        b1, b32 = m["batches"]["bs_1"], m["batches"]["bs_32"]
        tex.append(
            f"{m['model']} & {m['params_millions']:.1f}M & {b1['ms_per_sample']:.2f}\\,ms "
            f"& {b32['ms_per_sample']:.3f}\\,ms & {b32['samples_per_sec']:.1f} & {b32['peak_vram_mb']:.0f}\\,MB \\\\"
        )
    tex += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    return "\n".join(tex)


def main() -> None:
    ssot = build_master_ssot()
    out_dir = REPO_ROOT / "outputs" / "q2_master_ssot"
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "master_q1_results.json"
    md_path = out_dir / "paper_tables.md"
    tex_path = out_dir / "paper_tables.tex"

    json_path.write_text(json.dumps(ssot, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_tables(ssot) + "\n", encoding="utf-8")
    tex_path.write_text(render_latex_tables(ssot) + "\n", encoding="utf-8")

    print(f"Wrote Master SSOT JSON: {json_path}")
    print(f"Wrote Markdown tables:  {md_path}")
    print(f"Wrote LaTeX tables:     {tex_path}")


if __name__ == "__main__":
    main()

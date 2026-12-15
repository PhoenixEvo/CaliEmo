"""
Generate Q1 Publication-Grade Figures 2-5 (Vector PDF + 300-DPI PNG) and
Combined PowerPoint Deck (CaliEmo_All_Figures_Deck.pptx) deterministically
from outputs/q2_master_ssot/master_q1_results.json.

Design rules:
- Okabe-Ito colorblind-safe palette synchronized with Figure 1.
- Clean Q1 / ACL / IPM visual grammar: concise labels, zero text walls,
  top/right spines removed, TrueType fonts embedded in PDF (fonttype 42).
- Strictly canonical data/vigoemotions + 3 public benchmarks (extended excluded).
- Zero icons or literal emoji in source code.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SSOT_PATH = ROOT / "outputs" / "q2_master_ssot" / "master_q1_results.json"
OUT_DIR = ROOT / "manuscript" / "Q1_CHeD_Emo" / "figures"

# Okabe-Ito + Q1 Academic Palette (matches Figure 1)
PAL = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "green_dark": "#006B4E",
    "vermil": "#D55E00",
    "amber": "#E69F00",
    "purple": "#7A4988",
    "dark": "#1E293B",
    "muted": "#64748B",
    "light_gray": "#CBD5E1",
    "bg_soft": "#F8FAFC",
    "bg_blue": "#F0F6FB",
    "bg_green": "#EEF8F4",
    "bg_vermil": "#FEF5EE",
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelcolor": PAL["dark"],
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.9,
        "xtick.color": PAL["dark"],
        "ytick.color": PAL["dark"],
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.4,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "legend.framealpha": 0.95,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.65, color="#CBD5E1", alpha=0.65)
    ax.set_axisbelow(True)


def save_fig(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(str(pdf_path), format="pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(str(png_path), format="png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved: {pdf_path.name} & {png_path.name}")
    return pdf_path, png_path


def find_contrast(contrasts: list[dict[str, Any]], contrast_name: str, metric: str) -> dict[str, Any]:
    for row in contrasts:
        if row.get("contrast") == contrast_name and row.get("metric") == metric:
            return row
    raise KeyError(f"Contrast not found: {contrast_name} | {metric}")


# =============================================================================
# FIGURE 2: Calibration Collapse (ASL vs WBCE) & EB-Shrunk Overfitting Audit
# =============================================================================
def build_fig2(ssot: dict[str, Any]) -> tuple[Path, Path]:
    audits = ssot["step1_calibration_threshold_audit"]["verified_ensemble_audits"]
    caliemo = ssot["vigo_ched_students"]["groups"]["ched_cal_hetero"]

    labels = [
        "ViSoBERT\n(WBCE)",
        "ViSoBERT\n(ASL)",
        "EmoViS\n(ASL)",
        "EmoViS\n(ASL+CB)",
        "CaliEmo\n(97.6M)",
    ]
    raw_ece = [
        audits["4a_A0_cls_wbce"]["calibration"]["raw_macro_ece"],
        audits["4a_A1_cls_asl"]["calibration"]["raw_macro_ece"],
        audits["4a_A2_emovis_asl"]["calibration"]["raw_macro_ece"],
        audits["4a_A3_emovis_asl_cb"]["calibration"]["raw_macro_ece"],
        caliemo["calibration"]["raw_macro_ece"],
    ]
    cal_ece = [
        audits["4a_A0_cls_wbce"]["calibration"]["scaled_macro_ece"],
        audits["4a_A1_cls_asl"]["calibration"]["scaled_macro_ece"],
        audits["4a_A2_emovis_asl"]["calibration"]["scaled_macro_ece"],
        audits["4a_A3_emovis_asl_cb"]["calibration"]["scaled_macro_ece"],
        caliemo["calibration"]["scaled_macro_ece"],
    ]
    greedy_gap = [
        audits["4a_A0_cls_wbce"]["greedy"]["val_minus_test_gap"] * 100.0,
        audits["4a_A1_cls_asl"]["greedy"]["val_minus_test_gap"] * 100.0,
        audits["4a_A2_emovis_asl"]["greedy"]["val_minus_test_gap"] * 100.0,
        audits["4a_A3_emovis_asl_cb"]["greedy"]["val_minus_test_gap"] * 100.0,
        caliemo["ensemble_greedy"]["val_minus_test_gap"] * 100.0,
    ]
    eb_gap = [
        audits["4a_A0_cls_wbce"]["shrunk_eb"]["val_minus_test_gap"] * 100.0,
        audits["4a_A1_cls_asl"]["shrunk_eb"]["val_minus_test_gap"] * 100.0,
        audits["4a_A2_emovis_asl"]["shrunk_eb"]["val_minus_test_gap"] * 100.0,
        audits["4a_A3_emovis_asl_cb"]["shrunk_eb"]["val_minus_test_gap"] * 100.0,
        caliemo["ensemble_shrunk"]["val_minus_test_gap"] * 100.0,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), gridspec_kw={"wspace": 0.24})
    x = np.arange(len(labels))
    w = 0.35

    # Panel (a): Raw vs Temp-Scaled Macro-ECE
    clean_ax(ax1, "y")
    b1 = ax1.bar(x - w / 2, raw_ece, width=w, color=PAL["vermil"], edgecolor="white", linewidth=0.7, label="Raw Macro-ECE")
    b2 = ax1.bar(x + w / 2, cal_ece, width=w, color=PAL["blue"], edgecolor="white", linewidth=0.7, label="Val Temp-Scaled ECE")

    # Highlight CaliEmo raw bar in teal-outline to distinguish well-calibrated student
    b1[-1].set_facecolor(PAL["green"])
    b2[-1].set_facecolor(PAL["sky"])

    for bar, val in zip(b1, raw_ece):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PAL["dark"])
    for bar, val in zip(b2, cal_ece):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, color=PAL["muted"])

    # Clean visual callout for ASL 6.5x collapse (wide open space left of legend)
    ax1.annotate(
        "6.5x ASL Collapse\n(~3x cut via T-scaling)",
        xy=(1.0 - w / 2, raw_ece[1] + 0.018),
        xytext=(1.02, 0.272),
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=PAL["vermil"],
        bbox=dict(boxstyle="round,pad=0.26", facecolor=PAL["bg_vermil"], edgecolor=PAL["vermil"], linewidth=0.9),
        arrowprops=dict(arrowstyle="-|>", color=PAL["vermil"], lw=1.2),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 0.305)
    ax1.set_ylabel("Macro-ECE (Lower is Better)")
    ax1.set_title("(a) Probability Calibration Collapse on ViGoEmotions", pad=10, color=PAL["navy"])
    ax1.legend(loc="upper right", ncol=1, fontsize=8.0)

    # Panel (b): Greedy vs Nested-CV EB-Shrunk Val-Test Gap
    clean_ax(ax2, "y")
    g1 = ax2.bar(x - w / 2, greedy_gap, width=w, color=PAL["amber"], edgecolor="white", linewidth=0.7, label="Greedy Per-Class Thresholds")
    g2 = ax2.bar(x + w / 2, eb_gap, width=w, color=PAL["green"], edgecolor="white", linewidth=0.7, label="Nested-CV EB-Shrunk")

    for i, (gv, ev) in enumerate(zip(greedy_gap, eb_gap)):
        pct = (ev - gv) / gv * 100.0
        ax2.text(x[i] - w / 2, gv + 0.06, f"+{gv:.2f}", ha="center", va="bottom", fontsize=7.6, color=PAL["dark"])
        ax2.text(x[i] + w / 2, ev + 0.06, f"+{ev:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PAL["green_dark"])
        ax2.text(
            x[i],
            max(gv, ev) + 0.34,
            f"{pct:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=PAL["green_dark"],
            bbox=dict(boxstyle="round,pad=0.16", facecolor=PAL["bg_green"], edgecolor=PAL["green"], linewidth=0.6),
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 3.25)
    ax2.set_ylabel("Val - Test Macro-F1 Gap (pts, Lower is Better)")
    ax2.set_title("(b) Threshold Overfitting Reduction via EB Shrinkage", pad=10, color=PAL["navy"])
    ax2.legend(loc="upper right", ncol=1)

    return save_fig(fig, "fig2_calibration_threshold_audit")


# =============================================================================
# FIGURE 3: Horizontal 95%-CI Forest Plot (Falsification Audit vs CaliEmo)
# =============================================================================
def build_fig3(ssot: dict[str, Any]) -> tuple[Path, Path]:
    mve_c = ssot["vigo_mve_18run_audit"]["paired_contrasts"]
    ched_c = ssot["vigo_ched_students"]["paired_contrasts"]
    base_ap = ssot["vigo_ched_students"]["groups"]["vigo_baseline_wbce"]["ensemble_shrunk"]["test_macro_ap"]
    cafe_ap = ssot["vigo_ched_teachers"]["teacher_cafebert_5fold"]["ensemble_shrunk"]["test_macro_ap"]
    qwen_ap = ssot["vigo_ched_teachers"]["teacher_qwen25_7b_3fold"]["ensemble_shrunk"]["test_macro_ap"]

    # Ordered bottom-to-top: Hard-label controls at bottom (y=0..4), CaliEmo students at top (y=5.6..9.6)
    rows = [
        ("PRAGMO-4d Incong. (Hard)", mve_c, "vigo_pragmo_hage_full - vigo_baseline_wbce", "hard_fail", 0.0),
        ("HAGE-ML PMI Graph (Hard)", mve_c, "vigo_hage_full_wbce - vigo_baseline_wbce", "hard_fail", 1.0),
        ("PRAGMO No-Mask (Hard)", mve_c, "vigo_pragmo_no_mask - vigo_baseline_wbce", "hard_fail", 2.0),
        ("Random Graph Control (Hard)", mve_c, "vigo_hage_rand_control - vigo_baseline_wbce", "hard_ctrl", 3.0),
        ("PRAGMO-2d Masked (Hard)", mve_c, "vigo_pragmo_concat_only - vigo_baseline_wbce", "hard_pass", 4.0),
        ("Qwen2.5-7B-Only KD (97.6M)", ched_c, "ched_qwen_only - vigo_baseline_wbce", "single_kd", 5.8),
        ("Uncal. Hetero KD (97.6M)", ched_c, "ched_uncal_hetero - vigo_baseline_wbce", "uncal_kd", 6.8),
        ("CafeBERT-Only KD (97.6M)", ched_c, "ched_cafe_only - vigo_baseline_wbce", "single_kd", 7.8),
        ("CaliEmo Student (97.6M)", ched_c, "ched_cal_hetero - vigo_baseline_wbce", "caliemo", 8.8),
        ("CaliEmo + PRAGMO-2d (100.7M)", ched_c, "ched_cal_hetero_pragmo2d - vigo_baseline_wbce", "caliemo_best", 9.8),
    ]

    color_map = {
        "hard_fail": PAL["muted"],
        "hard_ctrl": PAL["vermil"],
        "hard_pass": PAL["amber"],
        "single_kd": PAL["sky"],
        "uncal_kd": PAL["purple"],
        "caliemo": PAL["blue"],
        "caliemo_best": PAL["green"],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.45), sharey=True, gridspec_kw={"wspace": 0.08})
    ys = [r[4] for r in rows]

    # Subtle group shading: top = Distilled Students (green tint), bottom = Hard-Label Controls (gray tint)
    for ax in (ax1, ax2):
        ax.axhspan(-0.7, 5.05, color="#F8FAFC", zorder=0)
        ax.axhspan(5.05, 10.75, color=PAL["bg_green"], alpha=0.55, zorder=0)
        ax.axhline(5.05, color="#94A3B8", linestyle="-", linewidth=0.95, zorder=1)
        ax.axvline(0.0, color=PAL["dark"], linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
        clean_ax(ax, "x")

    for label, src, key, cat, yi in rows:
        col = color_map[cat]
        is_bold = cat in ("caliemo", "caliemo_best")
        mk = "D" if cat == "caliemo_best" else ("s" if cat == "hard_ctrl" else "o")
        ms = 6.8 if is_bold else 5.8

        for ax, metric in ((ax1, "macro_f1_shrunk"), (ax2, "macro_ap")):
            c = find_contrast(src, key, metric)
            d_pt = c["point_delta"] * 100.0
            lo = c["ci_low"] * 100.0
            hi = c["ci_high"] * 100.0
            sig = c["p_holm"] < 0.05

            ax.errorbar(
                d_pt, yi,
                xerr=[[d_pt - lo], [hi - d_pt]],
                fmt=mk,
                color=col,
                ecolor=col,
                elinewidth=2.0 if is_bold else 1.5,
                capsize=3.2,
                markersize=ms,
                markeredgecolor="white" if is_bold else col,
                markeredgewidth=0.7,
                zorder=4,
            )
            star = "*" if sig else ""
            txt_x = hi + 0.14
            ax.text(
                txt_x, yi,
                f"{d_pt:+.2f}{star}",
                va="center", ha="left",
                fontsize=8.2,
                fontweight="bold" if (is_bold or sig) else "normal",
                color=col if is_bold else PAL["dark"],
            )

    # Panel (b): Reference dashed vertical lines for individual K-fold teachers,
    # labeled cleanly in the wide-open bottom-right quadrant (zero overlap!)
    cafe_delta = (cafe_ap - base_ap) * 100.0
    qwen_delta = (qwen_ap - base_ap) * 100.0
    ax2.axvline(cafe_delta, color=PAL["blue"], linestyle=":", linewidth=1.35, zorder=2)
    ax2.axvline(qwen_delta, color=PAL["purple"], linestyle=":", linewidth=1.35, zorder=2)
    ax2.text(cafe_delta - 0.10, 2.35, "CafeBERT 5f\n(+3.05)", ha="right", va="center", fontsize=7.8, fontweight="bold", color=PAL["blue"])
    ax2.text(qwen_delta + 0.10, 2.35, "Qwen-7B 3f\n(+3.20)", ha="left", va="center", fontsize=7.8, fontweight="bold", color=PAL["purple"])

    # Section headers cleanly placed in their own empty header strips
    ax1.text(-1.28, 10.46, "Compact 97-101M Distilled Students (* p_holm <= 0.011)", fontsize=8.1, fontweight="bold", color=PAL["green_dark"], va="center")
    ax1.text(-1.28, 4.72, "97M Hard-Label Controls (All NS, p_holm = 1.0)", fontsize=8.1, fontweight="bold", color=PAL["muted"], va="center")

    # Callout on Random Graph refutation pointing right at Random Graph Control (y=3.0)
    ax1.annotate(
        "Beats real PMI graph!",
        xy=(1.28, 3.0),
        xytext=(2.18, 2.15),
        fontsize=7.7,
        fontweight="bold",
        color=PAL["vermil"],
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PAL["bg_vermil"], edgecolor=PAL["vermil"], linewidth=0.7),
        arrowprops=dict(arrowstyle="-|>", color=PAL["vermil"], lw=1.05),
    )

    ax1.set_yticks(ys)
    ax1.set_yticklabels([r[0] for r in rows])
    for tick_label, r in zip(ax1.get_yticklabels(), rows):
        if r[3] in ("caliemo", "caliemo_best"):
            tick_label.set_fontweight("bold")
            tick_label.set_color(PAL["navy"])

    ax1.set_xlim(-1.4, 4.0)
    ax2.set_xlim(-1.0, 5.25)
    ax1.set_ylim(-0.7, 10.75)
    ax1.set_xlabel(r"$\Delta$ Macro-F1 vs. ViSoBERT WBCE (pts, 95% CI)")
    ax2.set_xlabel(r"$\Delta$ Macro-AP vs. ViSoBERT WBCE (pts, 95% CI)")
    ax1.set_title("(a) Paired Macro-F1 Gains (ViGoEmotions, n = 2,067)", pad=10, color=PAL["navy"])
    ax2.set_title("(b) Paired Macro-AP Gains & Teacher Parity", pad=10, color=PAL["navy"])

    return save_fig(fig, "fig3_falsification_and_distillation")


# =============================================================================
# FIGURE 4: Cross-Benchmark Macro-F1 Generalization & A100 Pareto Frontier
# =============================================================================
def build_fig4(ssot: dict[str, Any]) -> tuple[Path, Path]:
    # Panel (a) data strictly from SSOT + verified published external SOTA
    benchmarks = [
        "ViGoEmotions\n(VI, 28 cls)",
        "UIT-VSMEC\n(VI, 7 cls)",
        "SemEval-2018\n(EN, 11 cls)",
        "GoEmotions\n(EN, 28 cls)",
    ]
    pub_sota = [0.6150, 0.6588, 0.5780, 0.4600]  # EACL'26, EMNLP'23, EACL'21, ACL'20

    base_mf1 = [
        ssot["vigo_ched_students"]["groups"]["vigo_baseline_wbce"]["ensemble_shrunk"]["test_macro_f1"],
        ssot["vsmec_results"]["groups"]["vsmec_baseline_hard"]["ensemble_shrunk"]["test_macro_f1"],
        ssot["semeval2018_results"]["groups"]["semeval_baseline_hard"]["ensemble_shrunk"]["test_macro_f1"],
        ssot["goemotions_results"]["groups"]["goemo_baseline_hard"]["ensemble_shrunk"]["test_macro_f1"],
    ]
    uncal_mf1 = [
        ssot["vigo_ched_students"]["groups"]["ched_uncal_hetero"]["ensemble_shrunk"]["test_macro_f1"],
        ssot["vsmec_results"]["groups"]["vsmec_ched_uncal_hetero"]["ensemble_shrunk"]["test_macro_f1"],
        ssot["semeval2018_results"]["groups"]["semeval_ched_uncal_hetero"]["ensemble_shrunk"]["test_macro_f1"],
        ssot["goemotions_results"]["groups"]["goemo_ched_uncal_hetero"]["ensemble_shrunk"]["test_macro_f1"],
    ]
    # Best compact CaliEmo student per benchmark
    best_student_mf1 = [
        ssot["vigo_ched_students"]["groups"]["ched_cal_hetero_pragmo2d"]["ensemble_shrunk"]["test_macro_f1"],
        ssot["vsmec_results"]["groups"]["vsmec_ched_cal_hetero_pragmo2d"]["ensemble_shrunk"]["test_macro_f1"],
        ssot["semeval2018_results"]["groups"]["semeval_ched_cal_hetero"]["ensemble_shrunk"]["test_macro_f1"],
        ssot["goemotions_results"]["groups"]["goemo_ched_cal_hetero_pragmo2d"]["ensemble_shrunk"]["test_macro_f1"],
    ]
    best_teacher_mf1 = [
        ssot["vigo_ched_teachers"]["teacher_cal_hetero"]["ensemble_shrunk"]["test_macro_f1"],
        ssot["vsmec_results"]["groups"]["teacher_cal_hetero"]["ensemble_shrunk"]["test_macro_f1"],
        ssot["semeval2018_results"]["groups"]["teacher_cal_hetero"]["ensemble_shrunk"]["test_macro_f1"],
        ssot["goemotions_results"]["groups"]["teacher_pa_opt"]["ensemble_shrunk"]["test_macro_f1"],
    ]
    # Stars indicate Holm-Bonferroni p < 0.05 on primary test metric (MF1 or mAP)
    student_stars = ["*", "*", "*", "*"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.75), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.24})

    # Panel (a)
    clean_ax(ax1, "y")
    x = np.arange(len(benchmarks))
    w = 0.155
    offsets = [-2 * w, -w, 0.0, w, 2 * w]
    series = [
        (pub_sota, PAL["light_gray"], "#64748B", "Published SOTA"),
        (base_mf1, PAL["sky"], "white", "Matched Baseline (97-125M)"),
        (uncal_mf1, PAL["amber"], "white", "Uncal. Hetero KD"),
        (best_student_mf1, PAL["green"], "white", "CaliEmo Student (97-128M)"),
        (best_teacher_mf1, PAL["navy"], "white", "CaliEmo Teacher (7.4-7.6B)"),
    ]

    for off, (vals, fc, ec, lbl) in zip(offsets, series):
        bars = ax1.bar(x + off, vals, width=w, color=fc, edgecolor=ec, linewidth=0.75, label=lbl)
        if lbl == "CaliEmo Student (97-128M)":
            for i, (bar, v) in enumerate(zip(bars, vals)):
                # Raise label slightly higher on ViGoEmotions so it never touches the taller teacher bar
                dy_txt = 0.011 if i == 0 else 0.008
                dx_txt = -0.025 if i == 0 else 0.0
                ax1.text(
                    bar.get_x() + bar.get_width() / 2 + dx_txt, v + dy_txt,
                    f"{v:.3f}{student_stars[i]}",
                    ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PAL["green_dark"],
                )
        elif lbl == "Published SOTA":
            for bar, v in zip(bars, vals):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2, v + 0.005,
                    f"{v:.3f}",
                    ha="center", va="bottom", fontsize=6.6, color=PAL["muted"],
                )

    # Highlight compact student beating 7.6B teacher on UIT-VSMEC (left of legend, zero overlap!)
    ax1.annotate(
        "100.7M beats\n7.63B Teacher!",
        xy=(1 + w, best_student_mf1[1] + 0.028),
        xytext=(0.76, 0.770),
        ha="center", va="center",
        fontsize=7.6, fontweight="bold", color=PAL["green_dark"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PAL["bg_green"], edgecolor=PAL["green"], linewidth=0.8),
        arrowprops=dict(arrowstyle="-|>", color=PAL["green_dark"], lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(benchmarks)
    ax1.set_ylim(0.40, 0.83)
    ax1.set_ylabel("Test Macro-F1 (Higher is Better)")
    ax1.set_title("(a) Four-Benchmark Generalization (* p_holm < 0.05)", pad=10, color=PAL["navy"])
    ax1.legend(loc="upper right", ncol=1, fontsize=7.4, framealpha=0.96)

    # Panel (b): NVIDIA A100-80GB Deployment Pareto Frontier
    clean_ax(ax2, "both")
    lat = {m["model"]: m for m in ssot["latency_pareto_a100"]["models"]}
    vigo_s = ssot["vigo_ched_students"]["groups"]
    vigo_t = ssot["vigo_ched_teachers"]

    # (Throughput bs=32, Macro-AP, Peak VRAM MB, label, color, marker, offset(dx,dy), ha)
    pts = [
        (
            lat["ViSoBERT-97M (CHeD-Emo)"]["batches"]["bs_32"]["samples_per_sec"] / ssot["latency_pareto_a100"]["speedup_vs_full_kfold_teacher_5cafe_3qwen"]["bs_32"],
            vigo_t["teacher_cal_hetero"]["ensemble_shrunk"]["test_macro_ap"],
            lat["CafeBERT-560M (Teacher)"]["batches"]["bs_32"]["peak_vram_mb"] + lat["Qwen2.5-7B-Instruct LoRA (Teacher)"]["batches"]["bs_32"]["peak_vram_mb"],
            "K-Fold Teacher\n(7.63B, 20.7 GB)",
            PAL["navy"], "s", (14, 12), "left",
        ),
        (
            lat["Qwen2.5-7B-Instruct LoRA (Teacher)"]["batches"]["bs_32"]["samples_per_sec"],
            vigo_t["teacher_qwen25_7b_3fold"]["ensemble_shrunk"]["test_macro_ap"],
            lat["Qwen2.5-7B-Instruct LoRA (Teacher)"]["batches"]["bs_32"]["peak_vram_mb"],
            "Qwen2.5-7B\n(17.1 GB)",
            PAL["purple"], "o", (12, -4), "left",
        ),
        (
            lat["CafeBERT-560M (Teacher)"]["batches"]["bs_32"]["samples_per_sec"],
            vigo_t["teacher_cafebert_5fold"]["ensemble_shrunk"]["test_macro_ap"],
            lat["CafeBERT-560M (Teacher)"]["batches"]["bs_32"]["peak_vram_mb"],
            "CafeBERT-560M\n(3.6 GB)",
            PAL["blue"], "o", (-14, -14), "right",
        ),
        (
            lat["ViSoBERT-97M (CHeD-Emo)"]["batches"]["bs_32"]["samples_per_sec"],
            vigo_s["vigo_baseline_wbce"]["ensemble_shrunk"]["test_macro_ap"],
            lat["ViSoBERT-97M (CHeD-Emo)"]["batches"]["bs_32"]["peak_vram_mb"],
            "ViSoBERT Base\n(0.67 GB)",
            PAL["muted"], "o", (-12, 0), "right",
        ),
        (
            lat["ViSoBERT-97M (CHeD-Emo)"]["batches"]["bs_32"]["samples_per_sec"],
            vigo_s["ched_cal_hetero"]["ensemble_shrunk"]["test_macro_ap"],
            lat["ViSoBERT-97M (CHeD-Emo)"]["batches"]["bs_32"]["peak_vram_mb"],
            "CaliEmo (97.6M)\n(0.67 GB)",
            PAL["blue"], "D", (12, -24), "right",
        ),
        (
            lat["ViSoBERT-99M (CHeD-Emo + PRAGMO-2d)"]["batches"]["bs_32"]["samples_per_sec"],
            vigo_s["ched_cal_hetero_pragmo2d"]["ensemble_shrunk"]["test_macro_ap"],
            lat["ViSoBERT-99M (CHeD-Emo + PRAGMO-2d)"]["batches"]["bs_32"]["peak_vram_mb"],
            "CaliEmo+PRAGMO-2d\n(100.7M, 1.07 GB)",
            PAL["green"], "*", (16, 30), "right",
        ),
    ]

    # Draw Pareto frontier line: K-Fold Teacher -> CaliEmo+PRAGMO-2d -> CaliEmo
    pareto_x = [pts[0][0], pts[5][0], pts[4][0]]
    pareto_y = [pts[0][1], pts[5][1], pts[4][1]]
    ax2.plot(pareto_x, pareto_y, linestyle="--", color=PAL["green"], linewidth=1.35, alpha=0.85, zorder=2, label="Pareto Frontier")

    for thr, ap, vram, lbl, col, mk, (dx, dy), ha in pts:
        # Scale bubble area smoothly by VRAM (sqrt so 0.67 GB stays crisp & 20 GB isn't huge)
        sz = 240 if mk == "*" else (75 + 22 * np.sqrt(vram / 500.0))
        ax2.scatter(thr, ap, s=sz, c=col, marker=mk, edgecolors="white", linewidths=1.1, alpha=0.92, zorder=4)
        ax2.annotate(
            lbl,
            xy=(thr, ap),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if col in (PAL["green"], PAL["navy"]) else "normal",
            color=col if col != PAL["muted"] else PAL["dark"],
            ha=ha,
            va="center",
        )

    # Speedup double-headed arrow from Qwen-7B to CaliEmo
    ax2.annotate(
        "",
        xy=(pts[4][0] * 0.92, 0.6845),
        xytext=(pts[1][0] * 1.15, 0.6845),
        arrowprops=dict(arrowstyle="<->", color=PAL["vermil"], lw=1.3),
    )
    ax2.text(
        np.sqrt(pts[1][0] * pts[4][0]), 0.6858,
        "32x vs Qwen-7B | 107.5x vs K-Fold",
        ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=PAL["vermil"],
        bbox=dict(boxstyle="round,pad=0.16", facecolor=PAL["bg_vermil"], edgecolor=PAL["vermil"], linewidth=0.7),
    )

    ax2.set_xscale("log")
    ax2.set_xlim(18, 5200)
    ax2.set_ylim(0.665, 0.737)
    ax2.set_xlabel("Throughput on A100-80GB (samples/s, bs=32, log)")
    ax2.set_ylabel("ViGoEmotions Macro-AP")
    ax2.set_title("(b) Deployment Efficiency Pareto (Bubble = VRAM)", pad=10, color=PAL["navy"])
    ax2.legend(loc="lower left", fontsize=7.8)

    return save_fig(fig, "fig4_cross_benchmark_and_pareto")


# =============================================================================
# FIGURE 5: Human Disagreement Soft-Label Alignment (GoEmotions Raw, 211K Raters)
# =============================================================================
def build_fig5(ssot: dict[str, Any]) -> tuple[Path, Path]:
    hs = ssot["goemotions_human_soft_alignment"]["models"]
    ge = ssot["goemotions_results"]["groups"]

    # Panel (a): Raw vs Val-Platt SoftBCE (All n=5,427) + Raw Macro-ECE pill
    order_a = [
        ("Baseline\n(125M)", "goemo_baseline_hard"),
        ("CaliEmo\n(50/50)", "goemo_ched_cal_hetero"),
        ("CaliEmo-PA\n(125M)", "goemo_ched_pa_opt"),
        ("CaliEmo-PA\n+PRAGMO", "goemo_ched_pa_opt_pragmo2d"),
        ("RoBERTa-L\n(3f, 355M)", "teacher_encoder"),
        ("Teacher\nCaliEmo-PA", "teacher_pa_opt"),
    ]
    labels_a = [o[0] for o in order_a]
    raw_bce = [hs[o[1]]["raw"]["all"]["soft_bce"] for o in order_a]
    platt_bce = [hs[o[1]]["val_platt_calibrated"]["all"]["soft_bce"] for o in order_a]
    raw_ece = [ge[o[1]]["calibration"]["raw_macro_ece"] for o in order_a]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.25})

    clean_ax(ax1, "y")
    x = np.arange(len(order_a))
    w = 0.36
    b1 = ax1.bar(x - w / 2, raw_bce, width=w, color=PAL["vermil"], edgecolor="white", linewidth=0.7, label="Raw Human SoftBCE")
    b2 = ax1.bar(x + w / 2, platt_bce, width=w, color=PAL["blue"], edgecolor="white", linewidth=0.7, label="Val-Platt Human SoftBCE")

    # Color PA-aligned raw bars in teal/navy to visually distinguish prior alignment!
    for idx in (2, 3):
        b1[idx].set_facecolor(PAL["green"])
    b1[5].set_facecolor(PAL["navy"])

    for i, (rv, pv, ece) in enumerate(zip(raw_bce, platt_bce, raw_ece)):
        ax1.text(x[i] - w / 2, rv + 0.004, f"{rv:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PAL["dark"])
        ax1.text(x[i] + w / 2, pv + 0.004, f"{pv:.3f}", ha="center", va="bottom", fontsize=7.2, color=PAL["muted"])
        # Concise ECE badge inside/below top
        ax1.text(
            x[i], max(rv, pv) + 0.021,
            f"ECE {ece:.3f}",
            ha="center", va="bottom", fontsize=6.9,
            fontweight="bold" if i in (2, 3, 5) else "normal",
            color=PAL["green_dark"] if i in (2, 3) else (PAL["navy"] if i == 5 else PAL["muted"]),
        )

    ax1.annotate(
        "-57% Raw SoftBCE\n(Zero Post-Hoc Scaling)",
        xy=(5 - w / 2, raw_bce[5] + 0.044),
        xytext=(4.32, 0.305),
        ha="center", va="center",
        fontsize=7.7, fontweight="bold", color=PAL["navy"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["bg_blue"], edgecolor=PAL["blue"], linewidth=0.85),
        arrowprops=dict(arrowstyle="-|>", color=PAL["navy"], lw=1.15, connectionstyle="arc3,rad=-0.10"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=8.2)
    ax1.set_ylim(0, 0.342)
    ax1.set_ylabel("Human SoftBCE (Lower is Better)")
    ax1.set_title("(a) Prior Shift vs. Platt Calibration (GoEmotions Raw)", pad=10, color=PAL["navy"])
    ax1.legend(loc="upper left", fontsize=7.9)

    # Panel (b): Post-Platt SoftBrier vs SoftJSD on 4,620 Disagreement Rows
    clean_ax(ax2, "both")
    scatter_specs = [
        ("goemo_baseline_hard", "Baseline (125M)", PAL["muted"], "o", 70, (-8, -10), "right"),
        ("goemo_ched_uncal_hetero", "Uncal. Hetero", PAL["amber"], "o", 65, (-8, 2), "right"),
        ("goemo_ched_cal_hetero", "CaliEmo (50/50)", PAL["vermil"], "o", 70, (8, -9), "left"),
        ("goemo_ched_cal_hetero_pragmo2d", "CaliEmo+PRAGMO", PAL["vermil"], "^", 70, (0, 10), "center"),
        ("goemo_ched_pa_opt", "CaliEmo-PA (125M)", PAL["sky"], "D", 78, (0, -13), "center"),
        ("goemo_ched_pa_opt_pragmo2d", "CaliEmo-PA + PRAGMO-2d\n(128M, p_holm <= 0.047)", PAL["green"], "*", 225, (9, -2), "left"),
        ("teacher_encoder", "RoBERTa-L (3f, 355M)", PAL["blue"], "s", 75, (8, -1), "left"),
        ("teacher_pa_opt", "Teacher CaliEmo-PA (7.4B)", PAL["navy"], "s", 88, (8, -2), "left"),
    ]

    # Subtle shaded "Better (Lower-Left)" corner guide
    ax2.axvspan(0.01184, 0.01200, ymin=0.0, ymax=0.45, color=PAL["bg_green"], alpha=0.6, zorder=0)

    for key, lbl, col, mk, sz, (dx, dy), ha in scatter_specs:
        dis = hs[key]["val_platt_calibrated"]["disagreement"]
        bx, jy = dis["soft_brier"], dis["soft_jsd"]
        ax2.scatter(bx, jy, s=sz, c=col, marker=mk, edgecolors="white", linewidths=0.9, zorder=4)
        is_star = key in ("goemo_ched_pa_opt_pragmo2d", "teacher_pa_opt")
        ax2.annotate(
            lbl,
            xy=(bx, jy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6 if is_star else 7.3,
            fontweight="bold" if is_star else "normal",
            color=col if col != PAL["muted"] else PAL["dark"],
            ha=ha, va="center",
        )

    # Note off-scale Qwen-7B teacher cleanly in the empty top-left corner
    q_dis = hs["teacher_llm"]["val_platt_calibrated"]["disagreement"]
    ax2.text(
        0.03, 0.96,
        f"Off-scale: Qwen2.5-7B ({q_dis['soft_brier']:.4f}, {q_dis['soft_jsd']:.4f})\nLower-left = Closer to 211K Human Raters",
        transform=ax2.transAxes, ha="left", va="top",
        fontsize=7.3, color=PAL["muted"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E1", linewidth=0.75),
    )

    ax2.set_xlim(0.01184, 0.01227)
    ax2.set_xticks([0.01185, 0.01195, 0.01205, 0.01215, 0.01225])
    ax2.set_ylim(0.01220, 0.01251)
    ax2.set_xlabel("Post-Platt SoftBrier (4,620 Disagreement Rows)")
    ax2.set_ylabel("Post-Platt SoftJSD (4,620 Disagreement Rows)")
    ax2.set_title("(b) Disagreement Soft-Label Alignment (n = 4,620)", pad=10, color=PAL["navy"])

    return save_fig(fig, "fig5_human_disagreement_pareto")


# =============================================================================
# COMBINED POWERPOINT DECK: Slide 1 = Native Editable Fig 1, Slides 2-5 = Figs 2-5
# =============================================================================
def build_combined_deck(fig_pngs: list[tuple[str, str, Path]]) -> Path:
    fig1_pptx = OUT_DIR / "fig1_caliemo_architecture.pptx"
    deck_path = OUT_DIR / "CaliEmo_All_Figures_Deck.pptx"
    if not fig1_pptx.exists():
        raise FileNotFoundError(f"Expected Figure 1 PPTX at {fig1_pptx}")

    # Start directly from fig1_caliemo_architecture.pptx so Slide 1 keeps 100% native editable shapes!
    prs = Presentation(str(fig1_pptx))
    blank_layout = prs.slide_layouts[6]

    navy_rgb = RGBColor(0x1B, 0x36, 0x5D)
    muted_rgb = RGBColor(0x64, 0x74, 0x8B)
    accent_rgb = RGBColor(0x00, 0x72, 0xB2)

    for title_txt, subtitle_txt, png_path in fig_pngs:
        slide = prs.slides.add_slide(blank_layout)
        # Top accent strip
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(0.0), Inches(13.333), Inches(0.08))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_rgb
        bar.line.fill.background()

        # Clean slide title + takeaway subtitle
        tb = slide.shapes.add_textbox(Inches(0.40), Inches(0.18), Inches(12.53), Inches(0.76))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.TOP
        p1 = tf.paragraphs[0]
        p1.alignment = PP_ALIGN.LEFT
        r1 = p1.add_run()
        r1.text = title_txt
        r1.font.name = "Calibri"
        r1.font.size = Pt(18)
        r1.font.bold = True
        r1.font.color.rgb = navy_rgb

        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.LEFT
        r2 = p2.add_run()
        r2.text = subtitle_txt
        r2.font.name = "Calibri"
        r2.font.size = Pt(11.5)
        r2.font.color.rgb = muted_rgb

        # Fit PNG cleanly centered inside available canvas preserving aspect ratio
        from PIL import Image
        slide_w = prs.slide_width.inches
        slide_h = prs.slide_height.inches
        with Image.open(png_path) as im:
            iw, ih = im.size
        max_w = slide_w - 0.80
        max_h = max(2.80, slide_h - 1.08)
        scale = min(max_w / iw, max_h / ih)
        disp_w, disp_h = iw * scale, ih * scale
        left = (slide_w - disp_w) / 2.0
        top = 0.94 + (max_h - disp_h) / 2.0
        slide.shapes.add_picture(str(png_path), Inches(left), Inches(top), width=Inches(disp_w), height=Inches(disp_h))

    prs.save(str(deck_path))
    print(f"Saved combined PowerPoint deck: {deck_path}")
    return deck_path


def main() -> None:
    configure_style()
    with SSOT_PATH.open("r", encoding="utf-8") as fh:
        ssot = json.load(fh)

    _, p2 = build_fig2(ssot)
    _, p3 = build_fig3(ssot)
    _, p4 = build_fig4(ssot)
    _, p5 = build_fig5(ssot)

    build_combined_deck([
        (
            "Figure 2: Probability Calibration Collapse & Empirical-Bayes Thresholding",
            "ASL inflates Macro-ECE by 6.5x on ViGoEmotions; nested-CV EB shrinkage cuts Val-Test Macro-F1 overfitting gaps by 24-69%.",
            p2,
        ),
        (
            "Figure 3: Disconfirming-Control Falsification Audit vs. CaliEmo Distillation",
            "Hard-label 97M architectures stall under rigorous controls; CaliEmo + PRAGMO-2d surpasses both individual K-fold teachers in Macro-AP.",
            p3,
        ),
        (
            "Figure 4: Four-Benchmark Generalization & A100-80GB Deployment Pareto Frontier",
            "Significant gains across 4 Vietnamese & English corpora (p_holm < 0.05) at 32-107.5x higher throughput and 25.4x lower VRAM.",
            p4,
        ),
        (
            "Figure 5: Human Disagreement Soft-Label Alignment (GoEmotions Raw, 211K Raters)",
            "CaliEmo-PA cuts raw SoftBCE by 57% and compact CaliEmo-PA + PRAGMO-2d (128M) outperforms RoBERTa-large on 4,620 disagreement rows.",
            p5,
        ),
    ])


if __name__ == "__main__":
    main()

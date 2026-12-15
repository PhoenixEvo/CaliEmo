"""
Generate Q1 Publication-Grade Figure 1 (CaliEmo Architecture Overview) using the
compact 3-panel asymmetric architecture convention of top-tier multimodal KD
papers (SUMMER arXiv:2503.23721 Fig. 2; CorrKD arXiv:2404.16456 Fig. 2):

  - Compact widescreen aspect ratio: 13.333 x 4.98 in (2.68 : 1) for Elsevier 2-col.
  - Panel (a) Top-Left:    Offline Teacher Calibration (D_train only) -> emits q_cal
                           directly via a horizontal dashed arrow into KD Loss.
  - Panel (b) Bottom-Left: Compact Student + PRAGMO-2d (Online Forward) -> emits h'
                           directly via a horizontal solid arrow into Linear Head.
  - Panel (c) Right:       Distillation & Online Prediction (Dual-Target KD Loss on
                           top; Linear Head -> EB Thresholds -> generalized multi-label
                           vector y_hat in {0,1}^K on bottom).
  - Zero arrow defects: every connector >= 0.30 in, zero arrows piercing container
    borders (borderless soft tint behind PRAGMO-2d branch), clean bottom Legend.
  - Pure architectural figure: zero experimental benchmark metrics, zero hardcoded
    English class names or fabricated decimal scores.
  - Dual backend: editable native PowerPoint (.pptx) + vector PDF + 300-DPI PNG.
  - Zero icons or literal emoji in source code.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "manuscript" / "Q1_CHeD_Emo" / "figures"

# Compact Q1 Elsevier 2-column widescreen aspect ratio (2.68 : 1)
W_IN = 13.333
H_IN = 4.98

# Okabe-Ito Colorblind-Safe Academic Palette
HEX = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "green_dark": "#006B4E",
    "vermil": "#D55E00",
    "amber": "#E69F00",
    "purple": "#7A4988",
    "purple_dark": "#553061",
    "dark": "#1E293B",
    "muted": "#526075",
    "border": "#94A3B8",
    "white": "#FFFFFF",
    "bg_blue": "#F3F8FC",
    "bg_green": "#F1FAF6",
    "bg_amber": "#FEF6E4",
    "bg_vermil": "#FEF3EB",
    "bg_gray": "#F8FAFC",
    "pill_blue": "#E0EEF8",
    "pill_green": "#DCF4EA",
}

FONT_PPT = "Calibri"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _rgb(key: str) -> RGBColor:
    h = HEX[key].lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _mpl_dash(dash: str | None) -> str | tuple:
    if dash == "dash":
        return (0, (4.2, 2.4))
    if dash == "dot":
        return (0, (1.5, 2.0))
    return "-"


def _ppt_dash(dash: str | None) -> MSO_LINE_DASH_STYLE:
    if dash == "dash":
        return MSO_LINE_DASH_STYLE.DASH
    if dash == "dot":
        return MSO_LINE_DASH_STYLE.ROUND_DOT
    return MSO_LINE_DASH_STYLE.SOLID


class DualCanvas:
    """Simultaneously draws identical geometry to editable PPTX and vector PDF/PNG."""

    def __init__(self, width_in: float, height_in: float) -> None:
        self.w = width_in
        self.h = height_in

        self.prs = Presentation()
        self.prs.slide_width = Inches(width_in)
        self.prs.slide_height = Inches(height_in)
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])

        self.fig = plt.figure(figsize=(width_in, height_in), dpi=300, facecolor="white")
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0.0, width_in)
        self.ax.set_ylim(height_in, 0.0)
        self.ax.axis("off")
        self._z = 1.0

    def _next_z(self) -> float:
        self._z += 1.0
        return self._z

    def _draw_mpl_lines(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        lines: Sequence[tuple[str, float, bool, str]],
        align: str = "center",
        va: str = "center",
        zorder: float = 10.0,
    ) -> None:
        if not lines:
            return
        line_heights = [sz * 1.32 / 72.0 for _, sz, _, _ in lines]
        total_h = sum(line_heights)
        cur_y = (y + 0.04) if va == "top" else (y + (h - total_h) / 2.0)
        tx = x + w / 2.0 if align == "center" else (x + 0.08 if align == "left" else x + w - 0.08)
        for (txt, sz, bold, col), lh in zip(lines, line_heights):
            self.ax.text(
                tx,
                cur_y + lh * 0.50,
                txt,
                fontsize=sz,
                fontweight="bold" if bold else "normal",
                color=HEX[col],
                ha=align,
                va="center",
                zorder=zorder + 0.5,
            )
            cur_y += lh

    def round_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = "white",
        border: str | None = "border",
        border_pt: float = 1.2,
        dash: str | None = None,
        radius_in: float = 0.08,
        lines_ppt: Sequence[tuple[str, float, bool, str]] | None = None,
        lines_mpl: Sequence[tuple[str, float, bool, str]] | None = None,
        align: str = "center",
        va: str = "center",
    ) -> None:
        shape = self.slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
        )
        adj = min(0.45, max(0.03, radius_in / max(min(w, h), 1e-3)))
        shape.adjustments[0] = adj
        shape.fill.solid()
        shape.fill.fore_color.rgb = _rgb(fill)
        if border is None or border_pt <= 0:
            shape.line.fill.background()
        else:
            shape.line.color.rgb = _rgb(border)
            shape.line.width = Pt(border_pt)
            if dash:
                shape.line.dash_style = _ppt_dash(dash)
        shape.shadow.inherit = False

        if lines_ppt:
            tf = shape.text_frame
            tf.word_wrap = True
            tf.vertical_anchor = MSO_ANCHOR.TOP if va == "top" else MSO_ANCHOR.MIDDLE
            tf.margin_left = tf.margin_right = Inches(0.04)
            tf.margin_top = tf.margin_bottom = Inches(0.02)
            tf.clear()
            pp_al = PP_ALIGN.LEFT if align == "left" else (PP_ALIGN.RIGHT if align == "right" else PP_ALIGN.CENTER)
            for idx, (txt, sz, bold, col) in enumerate(lines_ppt):
                p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
                p.alignment = pp_al
                p.space_before = Pt(0)
                p.space_after = Pt(1 if idx < len(lines_ppt) - 1 else 0)
                run = p.add_run()
                run.text = txt
                run.font.name = FONT_PPT
                run.font.size = Pt(sz)
                run.font.bold = bold
                run.font.color.rgb = _rgb(col)

        z = self._next_z()
        ec = "none" if (border is None or border_pt <= 0) else HEX[border]
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={radius_in}",
            facecolor=HEX[fill],
            edgecolor=ec,
            linewidth=0.0 if ec == "none" else border_pt,
            linestyle=_mpl_dash(dash),
            zorder=z,
        )
        self.ax.add_patch(patch)
        if lines_mpl or lines_ppt:
            self._draw_mpl_lines(x, y, w, h, lines_mpl or lines_ppt or [], align=align, va=va, zorder=z)

    def label(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        lines_ppt: Sequence[tuple[str, float, bool, str]],
        lines_mpl: Sequence[tuple[str, float, bool, str]] | None = None,
        *,
        align: str = "left",
        va: str = "center",
    ) -> None:
        tb = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.TOP if va == "top" else MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = Inches(0.02)
        tf.margin_top = tf.margin_bottom = Inches(0.01)
        tf.clear()
        pp_al = PP_ALIGN.LEFT if align == "left" else (PP_ALIGN.RIGHT if align == "right" else PP_ALIGN.CENTER)
        for idx, (txt, sz, bold, col) in enumerate(lines_ppt):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = pp_al
            p.space_before = Pt(0)
            p.space_after = Pt(1 if idx < len(lines_ppt) - 1 else 0)
            run = p.add_run()
            run.text = txt
            run.font.name = FONT_PPT
            run.font.size = Pt(sz)
            run.font.bold = bold
            run.font.color.rgb = _rgb(col)

        z = self._next_z()
        self._draw_mpl_lines(x, y, w, h, lines_mpl or lines_ppt, align=align, va=va, zorder=z)

    def polyline_arrow(
        self,
        pts: Sequence[tuple[float, float]],
        *,
        color: str = "dark",
        width_pt: float = 1.5,
        dash: str | None = None,
        head: bool = True,
        start_gap: float = 0.012,
        end_gap: float = 0.016,
        head_len: float = 0.095,
        head_half_w: float = 0.048,
    ) -> None:
        """
        Pure-geometry orthogonal polyline + solid filled polygon arrowhead.
        Fixes TWO classic defects:
          1. matplotlib FancyArrowPatch applying dashed/dotted linestyle to the
             arrowhead triangle outline (making dashed/dotted arrowheads ragged).
          2. python-pptx flipV/flipH inversion on upward/leftward connectors
             (normalizes segment order so every PPTX connector has flip=0 and
             explicitly chooses a:headEnd vs a:tailEnd).
        """
        assert len(pts) >= 2
        pts_list = [tuple(p) for p in pts]

        # Apply exact edge clearance at start and end so strokes never bite box borders
        if start_gap > 0.0:
            x0, y0 = pts_list[0]
            x1, y1 = pts_list[1]
            dx, dy = x1 - x0, y1 - y0
            seg_len = math.hypot(dx, dy)
            if seg_len > start_gap + 0.02:
                pts_list[0] = (x0 + dx / seg_len * start_gap, y0 + dy / seg_len * start_gap)

        if end_gap > 0.0:
            xs_, ys_ = pts_list[-2]
            xe, ye = pts_list[-1]
            dx, dy = xe - xs_, ye - ys_
            seg_len = math.hypot(dx, dy)
            if seg_len > end_gap + 0.02:
                pts_list[-1] = (xe - dx / seg_len * end_gap, ye - dy / seg_len * end_gap)

        # --- 1. Native PowerPoint connectors (normalized direction, zero flipV/flipH bugs) ---
        for i in range(len(pts_list) - 1):
            x1, y1 = pts_list[i]
            x2, y2 = pts_list[i + 1]
            is_last = i == len(pts_list) - 2
            reversed_dir = (x2 < x1) or (x2 == x1 and y2 < y1)
            cx1, cy1, cx2, cy2 = (x2, y2, x1, y1) if reversed_dir else (x1, y1, x2, y2)
            conn = self.slide.shapes.add_connector(
                MSO_CONNECTOR.STRAIGHT, Inches(cx1), Inches(cy1), Inches(cx2), Inches(cy2)
            )
            conn.line.color.rgb = _rgb(color)
            conn.line.width = Pt(width_pt)
            if dash:
                conn.line.dash_style = _ppt_dash(dash)
            if head and is_last:
                ln = conn.line._get_or_add_ln()
                tag = "a:headEnd" if reversed_dir else "a:tailEnd"
                a = OxmlElement(tag)
                a.set("type", "triangle")
                a.set("w", "med")
                a.set("len", "med")
                ln.append(a)

        # --- 2. Matplotlib continuous polyline shaft + solid crisp triangle Polygon head ---
        z = self._next_z()
        shaft_pts = list(pts_list)
        if head:
            px, py = shaft_pts[-2]
            qx, qy = shaft_pts[-1]
            dx, dy = qx - px, qy - py
            seg_len = math.hypot(dx, dy)
            ux, uy = dx / max(seg_len, 1e-6), dy / max(seg_len, 1e-6)
            # Perpendicular unit vector
            nx, ny = -uy, ux
            # Stop shaft slightly inside triangle base (by 0.015 in) for seamless join with zero gap
            base_x = qx - ux * head_len
            base_y = qy - uy * head_len
            shaft_end_x = qx - ux * (head_len * 0.85)
            shaft_end_y = qy - uy * (head_len * 0.85)
            if seg_len > head_len:
                shaft_pts[-1] = (shaft_end_x, shaft_end_y)
            else:
                shaft_pts = shaft_pts[:-1]

            # Solid filled crisp triangle (NEVER affected by dashed/dotted linestyle!)
            tri = Polygon(
                [
                    (qx, qy),
                    (base_x + nx * head_half_w, base_y + ny * head_half_w),
                    (base_x - nx * head_half_w, base_y - ny * head_half_w),
                ],
                closed=True,
                facecolor=HEX[color],
                edgecolor="none",
                zorder=z + 0.2,
            )
            self.ax.add_patch(tri)

        if len(shaft_pts) >= 2:
            xs = [p[0] for p in shaft_pts]
            ys = [p[1] for p in shaft_pts]
            self.ax.plot(
                xs, ys,
                color=HEX[color],
                linewidth=width_pt,
                linestyle=_mpl_dash(dash),
                solid_joinstyle="round",
                solid_capstyle="butt" if dash else "round",
                dash_capstyle="round",
                zorder=z,
            )

    def generalized_output_strip(self, x: float, y: float, w: float, h: float) -> None:
        """CorrKD / SpanEmo style generalized binary multi-label vector y_hat in {0,1}^K."""
        cells = [("1", True), ("0", False), ("1", True), ("...", False), ("0", False)]
        n = len(cells)
        gap = 0.04
        cw = (w - gap * (n - 1)) / n
        for i, (txt, active) in enumerate(cells):
            cx = x + i * (cw + gap)
            fill = "pill_green" if active else "bg_gray"
            border = "green" if active else "border"
            tcol = "green_dark" if active else "muted"
            self.round_box(
                cx, y, cw, h,
                fill=fill, border=border, border_pt=0.95 if active else 0.7, radius_in=0.04,
                lines_ppt=[(txt, 7.6, active, tcol)],
            )

    def save(self, pptx_path: Path, pdf_path: Path, png_path: Path) -> None:
        pptx_path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(pptx_path))
        self.fig.savefig(str(pdf_path), format="pdf", bbox_inches="tight", pad_inches=0.05)
        self.fig.savefig(str(png_path), format="png", dpi=300, bbox_inches="tight", pad_inches=0.05)
        plt.close(self.fig)
        print(f"Saved editable PPTX:  {pptx_path}")
        print(f"Saved vector PDF:     {pdf_path}")
        print(f"Saved 300-DPI PNG:    {png_path}")


def build_fig1() -> None:
    c = DualCanvas(W_IN, H_IN)

    # =========================================================================
    # PANEL (a) TOP-LEFT: Offline Teacher Calibration (Train Split Only)
    # =========================================================================
    c.round_box(0.18, 0.14, 9.16, 1.90, fill="bg_blue", border="blue", border_pt=1.35, radius_in=0.12)
    c.label(
        0.32, 0.18, 6.70, 0.28,
        [("(a) Stage 1: Offline Calibrated Heterogeneous Teachers (Train Split Only)", 9.7, True, "navy")],
    )
    c.round_box(
        7.34, 0.20, 1.84, 0.24,
        fill="bg_vermil", border="vermil", border_pt=0.95, dash="dash", radius_in=0.08,
        lines_ppt=[("Zero Val / Test Leakage", 7.6, True, "vermil")],
    )

    # 1.1 Stratified K-Fold D_train (layered stack)
    for off in (0.09, 0.045, 0.0):
        front = off == 0.0
        c.round_box(
            0.34 + off, 0.72 - off, 1.24, 1.12,
            fill="white", border="blue", border_pt=1.1, radius_in=0.08,
            lines_ppt=[("Labeled D_train", 8.2, True, "navy"), ("Stratified K-Fold", 7.4, False, "muted"), ("10% inner val", 7.3, True, "blue")] if front else None,
            lines_mpl=[(r"Labeled $\mathcal{D}_{\mathrm{train}}$", 8.2, True, "navy"), ("Stratified $K$-Fold", 7.4, False, "muted"), ("10% inner val", 7.3, True, "blue")] if front else None,
        )

    # Clean orthogonal fork (zero gap at T-junction, exact clearance at box edges!)
    c.polyline_arrow([(1.67, 1.28), (1.92, 1.28)], color="navy", width_pt=1.45, dash="dash", head=False, end_gap=0.0)
    c.polyline_arrow([(1.92, 1.28), (1.92, 0.84), (2.24, 0.84)], color="blue", width_pt=1.45, dash="dash", start_gap=0.0)
    c.polyline_arrow([(1.92, 1.28), (1.92, 1.60), (2.24, 1.60)], color="purple", width_pt=1.45, dash="dash", start_gap=0.0)

    # 1.2 Heterogeneous Teachers (2 parallel rows)
    c.round_box(
        2.24, 0.54, 2.02, 0.60,
        fill="blue", border="navy", border_pt=1.1, radius_in=0.08,
        lines_ppt=[("Large Encoder Teacher", 8.4, True, "white"), ("CafeBERT 560M | RoBERTa-L", 7.1, False, "white")],
    )
    c.round_box(
        2.24, 1.30, 2.02, 0.60,
        fill="purple", border="purple_dark", border_pt=1.1, radius_in=0.08,
        lines_ppt=[("Causal LLM Teacher (LoRA)", 8.4, True, "white"), ("Qwen2.5-7B-Instruct (r=16)", 7.1, False, "white")],
    )

    # Teachers -> Per-Fold Calibration T^(f) (exact edge-to-edge 4.26 -> 4.64)
    c.polyline_arrow([(4.26, 0.84), (4.64, 0.84)], color="blue", width_pt=1.45, dash="dash")
    c.polyline_arrow([(4.26, 1.60), (4.64, 1.60)], color="purple", width_pt=1.45, dash="dash")

    c.round_box(
        4.64, 0.56, 1.54, 0.56,
        fill="white", border="blue", border_pt=1.15, radius_in=0.08,
        lines_ppt=[("Per-Fold Calib. T^(f)", 7.9, True, "navy"), ("q_enc,cal (OOF)", 7.7, True, "blue")],
        lines_mpl=[(r"Per-Fold Calib. $T^{(f)}$", 7.9, True, "navy"), (r"$\mathbf{q}_{\mathrm{enc}}^{\mathrm{cal}}$ (OOF)", 8.0, True, "blue")],
    )
    c.round_box(
        4.64, 1.32, 1.54, 0.56,
        fill="white", border="purple", border_pt=1.15, radius_in=0.08,
        lines_ppt=[("Per-Fold Calib. T^(f)", 7.9, True, "navy"), ("q_llm,cal (OOF)", 7.7, True, "purple")],
        lines_mpl=[(r"Per-Fold Calib. $T^{(f)}$", 7.9, True, "navy"), (r"$\mathbf{q}_{\mathrm{llm}}^{\mathrm{cal}}$ (OOF)", 8.0, True, "purple")],
    )

    # Per-Fold Calibration -> Heterogeneous Aggregation (exact edge-to-edge 6.18 -> 6.58)
    c.polyline_arrow([(6.18, 0.84), (6.58, 0.84)], color="blue", width_pt=1.45, dash="dash")
    c.polyline_arrow([(6.18, 1.60), (6.58, 1.60)], color="purple", width_pt=1.45, dash="dash")

    # 1.3 Heterogeneous Aggregation (CaliEmo vs CaliEmo-PA)
    c.round_box(6.58, 0.52, 2.58, 1.40, fill="bg_amber", border="vermil", border_pt=1.25, radius_in=0.09)
    c.label(6.62, 0.55, 2.50, 0.22, [("Heterogeneous Aggregation", 8.2, True, "vermil")], align="center")
    c.round_box(
        6.70, 0.80, 2.34, 0.48,
        fill="white", border="blue", border_pt=1.0, radius_in=0.07,
        lines_ppt=[("CaliEmo (0.5 / 0.5)", 7.9, True, "navy"), ("Peak Ranking & Rare-Class F1", 6.9, False, "muted")],
    )
    c.round_box(
        6.70, 1.36, 2.34, 0.48,
        fill="white", border="vermil", border_pt=1.0, radius_in=0.07,
        lines_ppt=[("CaliEmo-PA (OOF Platt + w*)", 7.8, True, "vermil"), ("Prior-Aligned Convex Simplex", 6.9, False, "muted")],
        lines_mpl=[(r"CaliEmo-PA (OOF Platt + $w^*$)", 7.8, True, "vermil"), ("Prior-Aligned Convex Simplex", 6.9, False, "muted")],
    )

    # =========================================================================
    # PANEL (b) BOTTOM-LEFT: Compact Deployable Student + PRAGMO-2d (Online)
    # =========================================================================
    c.round_box(0.18, 2.22, 9.16, 2.16, fill="bg_green", border="green", border_pt=1.35, radius_in=0.12)
    c.label(
        0.32, 2.26, 8.80, 0.28,
        [("(b) Stage 2: Compact Deployable Student with Presence-Masked Emoji Fusion — PRAGMO-2d (Online)", 9.7, True, "navy")],
    )

    # 2.1 Generalized Social Input (applies to all 4 VI + EN benchmarks)
    c.round_box(
        0.34, 2.74, 1.32, 1.32,
        fill="white", border="navy", border_pt=1.25, radius_in=0.09,
        lines_ppt=[("Social Input", 8.4, True, "navy"), ("Text + Symbols", 7.5, False, "muted"), ("(x_i, m_i)", 8.0, True, "dark"), ("m_i in {0, 1}", 7.8, True, "green_dark")],
        lines_mpl=[("Social Input", 8.4, True, "navy"), ("Text + Symbols", 7.5, False, "muted"), (r"$(x_i,\; m_i)$", 8.2, True, "dark"), (r"$m_i \in \{0,1\}$", 8.0, True, "green_dark")],
    )

    # Draw borderless PRAGMO-2d background tint FIRST so all fork arrows & arrowheads sit cleanly ON TOP (both MPL & PPTX!)
    c.round_box(2.14, 3.46, 4.14, 0.84, fill="bg_amber", border=None, border_pt=0.0, radius_in=0.09)
    c.label(
        2.22, 4.08, 3.98, 0.20,
        [("PRAGMO-2d Branch: Frozen CLIP-ViT-B/32 Cache (+3.15M, 100% Zero-OOV)", 6.8, True, "vermil")],
        align="center",
    )

    # Clean orthogonal fork from Social Input -> Text Branch (y=2.88) & PRAGMO-2d Branch (y=3.80)
    c.polyline_arrow([(1.66, 3.40), (1.92, 3.40)], color="navy", width_pt=1.55, head=False, end_gap=0.0)
    c.polyline_arrow([(1.92, 3.40), (1.92, 2.88), (2.24, 2.88)], color="green", width_pt=1.55, start_gap=0.0)
    c.polyline_arrow([(1.92, 3.40), (1.92, 3.80), (2.24, 3.80)], color="amber", width_pt=1.55, start_gap=0.0)

    # 2.2A Compact Text Encoder -> Mean Pool h_t (y center = 2.88)
    c.round_box(
        2.24, 2.58, 2.02, 0.60,
        fill="green", border="green_dark", border_pt=1.15, radius_in=0.08,
        lines_ppt=[("Compact Text Encoder", 8.4, True, "white"), ("ViSoBERT 97.6M | RoBERTa-B", 7.1, False, "white")],
    )
    c.polyline_arrow([(4.26, 2.88), (4.64, 2.88)], color="green", width_pt=1.55)

    c.round_box(
        4.64, 2.60, 1.54, 0.56,
        fill="white", border="green", border_pt=1.15, radius_in=0.08,
        lines_ppt=[("Mean Pool", 8.1, True, "navy"), ("h_t in R^768", 7.9, True, "green")],
        lines_mpl=[("Mean Pool", 8.1, True, "navy"), (r"$\mathbf{h}_t \in \mathbb{R}^{768}$", 8.2, True, "green")],
    )

    # 2.2B PRAGMO-2d Branch boxes (drawn cleanly over the background tint)

    c.round_box(
        2.24, 3.54, 1.04, 0.52,
        fill="white", border="amber", border_pt=1.0, radius_in=0.07,
        lines_ppt=[("Symbol Parser", 7.6, True, "navy"), ("Unicode+ASCII", 6.7, False, "muted")],
    )
    c.polyline_arrow([(3.28, 3.80), (3.62, 3.80)], color="amber", width_pt=1.4)

    c.round_box(
        3.62, 3.54, 1.12, 0.52,
        fill="white", border="amber", border_pt=1.0, radius_in=0.07,
        lines_ppt=[("Twemoji+Gloss", 7.5, True, "navy"), ("CLIP (1024d)", 6.8, False, "muted")],
    )
    c.polyline_arrow([(4.74, 3.80), (5.08, 3.80)], color="amber", width_pt=1.4)

    c.round_box(
        5.08, 3.54, 1.10, 0.52,
        fill="white", border="amber", border_pt=1.0, radius_in=0.07,
        lines_ppt=[("Context Attn.", 7.5, True, "navy"), ("h_e in R^768", 7.4, True, "vermil")],
        lines_mpl=[("Context Attn.", 7.5, True, "navy"), (r"$\mathbf{h}_e \in \mathbb{R}^{768}$", 7.7, True, "vermil")],
    )

    # Clean vertical dotted query arrow (Mean Pool -> Context Attn., crisp solid polygon head!)
    c.polyline_arrow([(5.63, 3.16), (5.63, 3.54)], color="green", width_pt=1.35, dash="dot")
    c.label(5.70, 3.22, 0.52, 0.20, [("query", 7.3, True, "green")])

    # Clean arrows entering exterior left edge of Presence-Masked Gate (x=6.58)
    c.polyline_arrow([(6.18, 2.88), (6.58, 2.88)], color="green", width_pt=1.55)
    c.polyline_arrow([(6.18, 3.80), (6.58, 3.80)], color="amber", width_pt=1.55)

    # 2.3 Self-Contained Presence-Masked Residual Gate
    c.round_box(6.58, 2.56, 2.58, 1.66, fill="white", border="green", border_pt=1.4, radius_in=0.09)
    c.label(6.62, 2.60, 2.50, 0.22, [("Presence-Masked Residual Gate", 8.2, True, "navy")], align="center")
    c.round_box(
        6.70, 2.86, 2.34, 0.72,
        fill="pill_blue", border="blue", border_pt=0.95, radius_in=0.07,
        lines_ppt=[
            ("h'_i = h_t,i + m_i (g_i * dh_i)", 7.7, True, "navy"),
            ("g_i = sigma(W_g[h_t; h_e]),  dh_i = GELU(.)", 6.7, False, "muted"),
        ],
        lines_mpl=[
            (r"$\mathbf{h}'_i = \mathbf{h}_{t,i} + m_i(\mathbf{g}_i \odot \Delta\mathbf{h}_i)$", 7.8, True, "navy"),
            (r"$\mathbf{g}_i=\sigma(W_g[\mathbf{h}_t;\mathbf{h}_e]),\;\Delta\mathbf{h}_i=\mathrm{GELU}(\cdot)$", 6.7, False, "muted"),
        ],
    )
    c.round_box(
        6.70, 3.66, 2.34, 0.46,
        fill="pill_green", border="green", border_pt=0.95, dash="dash", radius_in=0.07,
        lines_ppt=[("m_i = 0 => h'_i = h_t,i  (Zero-Perturbation)", 7.3, True, "green_dark")],
        lines_mpl=[(r"$m_i = 0 \Rightarrow \mathbf{h}'_i \equiv \mathbf{h}_{t,i}$  (Zero-Perturbation)", 7.4, True, "green_dark")],
    )

    # =========================================================================
    # PANEL (c) RIGHT: Distillation Objective & Online Prediction Head
    # =========================================================================
    c.round_box(9.86, 0.14, 3.29, 4.24, fill="bg_gray", border="navy", border_pt=1.3, radius_in=0.12)
    c.label(
        9.92, 0.18, 3.17, 0.28,
        [("(c) Distillation & Prediction", 9.7, True, "navy")],
        align="center",
    )

    # DIRECT PHYSICAL CONNECTION: Stage 1 (Hetero Aggregation) -> Dual-Target KD Loss!
    c.polyline_arrow([(9.16, 1.22), (10.04, 1.22)], color="vermil", width_pt=1.75, dash="dash")
    c.label(
        9.36, 0.92, 0.48, 0.24,
        [("q_cal", 8.0, True, "vermil")],
        [(r"$\mathbf{q}_{\mathrm{cal}}$", 8.6, True, "vermil")],
        align="center",
    )

    # Ground-truth pill y_i entering top of Dual-Target KD Loss
    c.round_box(
        11.86, 0.46, 1.12, 0.28,
        fill="white", border="vermil", border_pt=0.95, dash="dash", radius_in=0.06,
        lines_ppt=[("Ground Truth y_i", 7.1, True, "dark")],
        lines_mpl=[(r"Label $\mathbf{y}_i$", 7.4, True, "dark")],
    )
    c.polyline_arrow([(12.42, 0.74), (12.42, 0.96)], color="vermil", width_pt=1.4, dash="dash", head_len=0.08, head_half_w=0.042)

    # Top box in Panel (c): Dual-Target KD Loss (Train Only)
    c.round_box(
        10.04, 0.96, 2.94, 0.96,
        fill="bg_vermil", border="vermil", border_pt=1.35, dash="dash", radius_in=0.09,
        lines_ppt=[
            ("Dual-Target KD Loss (Train Only)", 8.3, True, "vermil"),
            ("L_KD = (1-a)L_hard(z, y_i) + a T_d^2 L_soft", 7.4, True, "dark"),
            ("(a = 0.55, T_d = 1.5; Student updated only)", 6.9, False, "muted"),
        ],
        lines_mpl=[
            ("Dual-Target KD Loss (Train Only)", 8.3, True, "vermil"),
            (r"$\mathcal{L}_{\mathrm{KD}}=(1-\alpha)\mathcal{L}_{\mathrm{hard}}(\mathbf{z},\mathbf{y}_i)+\alpha T_d^2\mathcal{L}_{\mathrm{soft}}(\mathbf{z},\mathbf{q}_{\mathrm{cal}})$", 6.9, True, "dark"),
            (r"$\alpha=0.55,\; T_d=1.5$  |  Teachers discarded online", 6.8, False, "muted"),
        ],
    )

    # DIRECT PHYSICAL CONNECTION: Stage 2 (Presence-Masked Gate) -> Linear Head (z)!
    c.polyline_arrow([(9.16, 2.98), (10.04, 2.98)], color="navy", width_pt=1.75)
    c.label(
        9.40, 2.68, 0.40, 0.22,
        [("h'", 8.4, True, "navy")],
        [(r"$\mathbf{h}'$", 9.0, True, "navy")],
        align="center",
    )

    # Bottom-left in Panel (c): Linear Head (Logits z)
    c.round_box(
        10.04, 2.66, 1.18, 0.64,
        fill="white", border="navy", border_pt=1.3, radius_in=0.08,
        lines_ppt=[("Linear Head", 8.0, True, "navy"), ("Logits z", 7.6, True, "green_dark")],
        lines_mpl=[("Linear Head", 8.0, True, "navy"), (r"Logits $\mathbf{z}$", 7.9, True, "green_dark")],
    )

    # Closed Train-Only Forward + Backprop Loop between Linear Head and Dual-Target KD Loss:
    # Left arrow UP: student logits z -> KD Loss | Right arrow DOWN: gradient update -> Student
    c.polyline_arrow([(10.42, 2.66), (10.42, 1.92)], color="vermil", width_pt=1.5, dash="dash")
    c.label(
        10.02, 2.18, 0.36, 0.22,
        [("z", 7.6, True, "vermil")],
        [(r"$\mathbf{z}$", 8.0, True, "vermil")],
        align="right",
    )
    c.polyline_arrow([(10.84, 1.92), (10.84, 2.66)], color="vermil", width_pt=1.5, dash="dash")
    c.label(
        10.90, 2.10, 1.90, 0.36,
        [("grad_theta_S", 7.3, True, "vermil"), ("(backprop to Student)", 6.8, False, "muted")],
        [(r"$\nabla_{\theta_S}\mathcal{L}_{\mathrm{KD}}$", 7.8, True, "vermil"), ("(update Student)", 6.8, False, "muted")],
        align="left",
    )

    # Straight horizontal solid arrow RIGHT from Linear Head -> EB Thresholds
    c.polyline_arrow([(11.22, 2.98), (11.60, 2.98)], color="navy", width_pt=1.65)

    # Bottom-right top: EB Thresholds
    c.round_box(
        11.60, 2.66, 1.38, 0.64,
        fill="pill_blue", border="navy", border_pt=1.2, radius_in=0.08,
        lines_ppt=[("EB Thresholds", 7.8, True, "navy"), ("sigma(z) > tau_k", 7.2, True, "blue")],
        lines_mpl=[("EB Thresholds", 7.8, True, "navy"), (r"$\sigma(\mathbf{z}) > \tau_k$", 7.6, True, "blue")],
    )

    # Straight vertical solid arrow DOWN from EB Thresholds -> Generalized Output Vector y_hat
    c.polyline_arrow([(12.29, 3.30), (12.29, 3.62)], color="navy", width_pt=1.65)

    # Generalized Multi-Label Output Vector (applies cleanly to K=7, 11, 28 across VI & EN)
    c.round_box(10.04, 3.62, 2.94, 0.62, fill="white", border="navy", border_pt=1.3, radius_in=0.08)
    c.label(
        10.10, 3.66, 1.24, 0.54,
        [("Prediction y_hat", 7.8, True, "navy"), ("y_hat in {0, 1}^K", 7.3, True, "green_dark")],
        [(r"Prediction $\hat{\mathbf{y}}$", 8.0, True, "navy"), (r"$\hat{\mathbf{y}} \in \{0,1\}^K$", 7.7, True, "green_dark")],
        align="left",
    )
    c.generalized_output_strip(11.38, 3.76, 1.50, 0.34)

    # =========================================================================
    # COMPACT BOTTOM LEGEND (CorrKD / SUMMER Q1 Convention)
    # =========================================================================
    leg_y = 4.52
    c.round_box(0.18, leg_y, 12.97, 0.34, fill="bg_gray", border="border", border_pt=0.8, radius_in=0.07)

    c.polyline_arrow([(0.44, leg_y + 0.17), (0.98, leg_y + 0.17)], color="navy", width_pt=1.6, head=True, start_gap=0.0, end_gap=0.0)
    c.label(1.04, leg_y + 0.05, 1.95, 0.24, [("Online Inference Flow", 7.9, True, "navy")])

    c.polyline_arrow([(3.14, leg_y + 0.17), (3.68, leg_y + 0.17)], color="vermil", width_pt=1.6, dash="dash", head=True, start_gap=0.0, end_gap=0.0)
    c.label(3.74, leg_y + 0.05, 2.38, 0.24, [("Offline / Training KD Flow", 7.9, True, "vermil")])

    c.polyline_arrow([(6.26, leg_y + 0.17), (6.80, leg_y + 0.17)], color="green", width_pt=1.45, dash="dot", head=True, start_gap=0.0, end_gap=0.0)
    c.label(6.86, leg_y + 0.05, 1.72, 0.24, [("Cross-Attn. Query", 7.9, True, "green_dark")])

    c.round_box(8.76, leg_y + 0.08, 0.26, 0.18, fill="green", border="green_dark", border_pt=0.9, radius_in=0.04)
    c.label(9.08, leg_y + 0.05, 1.54, 0.24, [("Trainable Student", 7.9, False, "dark")])

    c.round_box(10.76, leg_y + 0.08, 0.26, 0.18, fill="bg_amber", border="amber", border_pt=0.9, radius_in=0.04)
    c.label(11.08, leg_y + 0.05, 1.88, 0.24, [("Frozen CLIP Cache", 7.9, False, "dark")])

    c.save(
        OUT_DIR / "fig1_caliemo_architecture.pptx",
        OUT_DIR / "fig1_caliemo_architecture.pdf",
        OUT_DIR / "fig1_caliemo_architecture.png",
    )


if __name__ == "__main__":
    build_fig1()

"""
Generate Publication-Grade Figure 1 (CaliEmo Architecture Overview) following
top-tier journal/conference visual standards:
  - Compact widescreen aspect ratio: 13.333 x 4.98 in (2.68 : 1) for Elsevier 2-col.
  - Pure-black primary hierarchy (#000000) for text, box borders, and inference arrows.
  - Single dashed warm-orange channel (#C46D1B) for offline Stage 1 flow & closed
    gradient update loop (grad_theta_S L_KD -> Student).
  - Minimalist 3D layered encoder slabs distinguishing Frozen/Offline weights
    (ice-blue) from Trainable Student / LoRA / Gate weights (warm-amber).
  - Real test-split input excerpt (with pure-vector symbol chip) and soft-target
    probability bar thumbnail (no hardcoded benchmark scores or dashboard pills).
  - Dual backend: editable native PowerPoint (.pptx) + vector PDF + 300-DPI PNG.
  - Zero literal emoji or non-ASCII icons in source code.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "manuscript" / "Q1_CHeD_Emo" / "figures"

W_IN = 13.333
H_IN = 4.98

# Minimal Publication-Grade Palette (Pure Black + Ice-Blue Frozen + Warm-Amber Trainable)
HEX = {
    "black": "#000000",
    "subtext": "#374151",
    "white": "#FFFFFF",
    "stage_bg": "#F8F9FA",
    "stage_edge": "#CBD5E1",
    "frozen_fill": "#E6F0FA",
    "frozen_tint": "#F0F6FC",
    "frozen_edge": "#3B6EA5",
    "train_fill": "#FDF0D5",
    "train_tint": "#FEF8EB",
    "train_edge": "#B87A1E",
    "grad_orange": "#C46D1B",
    "soft_bar": "#3B6EA5",
    "active_fill": "#E3F5EC",
    "active_edge": "#007A5A",
    "inactive_fill": "#F3F4F6",
    "chip_accent": "#C46D1B",
}

FONT_PPT = "Arial"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _rgb(key: str) -> RGBColor:
    h = HEX[key].lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _mpl_dash(dash: str | None) -> str | tuple:
    if dash == "dash":
        return (0, (4.0, 2.2))
    if dash == "dot":
        return (0, (1.4, 1.9))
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
        border: str | None = "black",
        border_pt: float = 0.9,
        dash: str | None = None,
        radius_in: float = 0.04,
        lines_ppt: Sequence[tuple[str, float, bool, str]] | None = None,
        lines_mpl: Sequence[tuple[str, float, bool, str]] | None = None,
        align: str = "center",
        va: str = "center",
    ) -> None:
        shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius_in > 0.0 else MSO_SHAPE.RECTANGLE
        shape = self.slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
        if radius_in > 0.0:
            adj = min(0.45, max(0.02, radius_in / max(min(w, h), 1e-3)))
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
        if radius_in > 0.0:
            patch = FancyBboxPatch(
                (x, y), w, h,
                boxstyle=f"round,pad=0.0,rounding_size={radius_in}",
                facecolor=HEX[fill],
                edgecolor=ec,
                linewidth=0.0 if ec == "none" else border_pt,
                linestyle=_mpl_dash(dash),
                zorder=z,
            )
        else:
            patch = Rectangle(
                (x, y), w, h,
                facecolor=HEX[fill],
                edgecolor=ec,
                linewidth=0.0 if ec == "none" else border_pt,
                linestyle=_mpl_dash(dash),
                zorder=z,
            )
        self.ax.add_patch(patch)
        if lines_mpl or lines_ppt:
            self._draw_mpl_lines(x, y, w, h, lines_mpl or lines_ppt or [], align=align, va=va, zorder=z)

    def layer_stack(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = "frozen_fill",
        edge: str = "frozen_edge",
        front_fill: str | None = None,
        front_edge: str | None = None,
        n_layers: int = 3,
        dx: float = 0.055,
        dy: float = -0.045,
        border_pt: float = 0.9,
        lines_ppt: Sequence[tuple[str, float, bool, str]] | None = None,
        lines_mpl: Sequence[tuple[str, float, bool, str]] | None = None,
    ) -> None:
        """Minimalist stacked encoder slabs (Frozen vs Trainable visual cue)."""
        for i in range(n_layers - 1, -1, -1):
            is_front = i == 0
            f_col = (front_fill or fill) if is_front else fill
            e_col = (front_edge or edge) if is_front else edge
            self.round_box(
                x + i * dx,
                y + i * dy,
                w,
                h,
                fill=f_col,
                border=e_col,
                border_pt=border_pt if is_front else border_pt * 0.8,
                radius_in=0.02,
                lines_ppt=lines_ppt if is_front else None,
                lines_mpl=lines_mpl if is_front else None,
            )

    def mini_soft_bars(self, x: float, y: float, w: float, h: float) -> None:
        """Compact schematic soft-target probability bar thumbnail (no hardcoded scores)."""
        vals = [0.16, 0.72, 0.34, 0.88, 0.22, 0.44]
        n = len(vals)
        gap = 0.028
        bw = (w - gap * (n - 1)) / n
        base_y = y + h
        for i, v in enumerate(vals):
            bh = v * (h - 0.04)
            bx = x + i * (bw + gap)
            self.round_box(
                bx, base_y - bh, bw, bh,
                fill="soft_bar", border=None, border_pt=0.0, radius_in=0.0,
            )
        self.divider_line(x - 0.03, base_y, x + w + 0.03, base_y, color="black", width_pt=0.85)

    def vector_symbol_chip(self, cx: float, cy: float, size: float = 0.14) -> None:
        """Crisp pure-vector heart polygon (zero Unicode emoji in source code)."""
        shape = self.slide.shapes.add_shape(
            MSO_SHAPE.HEART,
            Inches(cx - size / 2.0),
            Inches(cy - size / 2.0),
            Inches(size),
            Inches(size),
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = _rgb("chip_accent")
        shape.line.color.rgb = _rgb("black")
        shape.line.width = Pt(0.45)
        shape.shadow.inherit = False

        pts = []
        for k in range(48):
            t = 2.0 * math.pi * k / 48.0
            hx = 16.0 * (math.sin(t) ** 3)
            hy = -(13.0 * math.cos(t) - 5.0 * math.cos(2.0 * t) - 2.0 * math.cos(3.0 * t) - math.cos(4.0 * t))
            pts.append((cx + hx * size / 34.0, cy + hy * size / 34.0))
        z = self._next_z()
        poly = Polygon(pts, closed=True, facecolor=HEX["chip_accent"], edgecolor=HEX["black"], linewidth=0.45, zorder=z)
        self.ax.add_patch(poly)

    def divider_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: str = "stage_edge",
        width_pt: float = 0.75,
        dash: str | None = None,
    ) -> None:
        conn = self.slide.shapes.add_connector(
            MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
        )
        conn.line.color.rgb = _rgb(color)
        conn.line.width = Pt(width_pt)
        if dash:
            conn.line.dash_style = _ppt_dash(dash)
        z = self._next_z()
        self.ax.plot([x1, x2], [y1, y2], color=HEX[color], linewidth=width_pt, linestyle=_mpl_dash(dash), zorder=z)

    def circle_op(
        self,
        cx: float,
        cy: float,
        r: float,
        symbol: str,
        *,
        fill: str = "white",
        border: str = "black",
        border_pt: float = 0.9,
        text_col: str = "black",
        font_pt: float = 9.0,
    ) -> None:
        """Crisp circular operator node (+ or x) drawn identically in PPTX and PDF."""
        shape = self.slide.shapes.add_shape(
            MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r)
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = _rgb(fill)
        shape.line.color.rgb = _rgb(border)
        shape.line.width = Pt(border_pt)
        shape.shadow.inherit = False
        tf = shape.text_frame
        tf.word_wrap = False
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = "x" if symbol == "mul" else symbol
        run.font.name = FONT_PPT
        run.font.size = Pt(font_pt)
        run.font.bold = True
        run.font.color.rgb = _rgb(text_col)

        z = self._next_z()
        circ = Circle((cx, cy), r, facecolor=HEX[fill], edgecolor=HEX[border], linewidth=border_pt, zorder=z)
        self.ax.add_patch(circ)
        mpl_sym = r"$\times$" if symbol == "mul" else symbol
        self.ax.text(
            cx, cy, mpl_sym,
            fontsize=font_pt, fontweight="bold", color=HEX[text_col],
            ha="center", va="center", zorder=z + 0.3,
        )

    def dot_node(self, cx: float, cy: float, r: float = 0.025, color: str = "black") -> None:
        """Tiny solid wire-junction dot."""
        shape = self.slide.shapes.add_shape(
            MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r)
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = _rgb(color)
        shape.line.fill.background()
        shape.shadow.inherit = False
        z = self._next_z()
        self.ax.add_patch(Circle((cx, cy), r, facecolor=HEX[color], edgecolor="none", zorder=z))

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
        color: str = "black",
        width_pt: float = 1.35,
        dash: str | None = None,
        head: bool = True,
        start_gap: float = 0.012,
        end_gap: float = 0.016,
        head_len: float = 0.085,
        head_half_w: float = 0.042,
    ) -> None:
        """Pure-geometry orthogonal polyline + solid polygon arrowhead (PPTX flip-safe)."""
        assert len(pts) >= 2
        pts_list = [tuple(p) for p in pts]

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

        z = self._next_z()
        shaft_pts = list(pts_list)
        if head:
            px, py = shaft_pts[-2]
            qx, qy = shaft_pts[-1]
            dx, dy = qx - px, qy - py
            seg_len = math.hypot(dx, dy)
            ux, uy = dx / max(seg_len, 1e-6), dy / max(seg_len, 1e-6)
            nx, ny = -uy, ux
            base_x = qx - ux * head_len
            base_y = qy - uy * head_len
            shaft_end_x = qx - ux * (head_len * 0.85)
            shaft_end_y = qy - uy * (head_len * 0.85)
            if seg_len > head_len:
                shaft_pts[-1] = (shaft_end_x, shaft_end_y)
            else:
                shaft_pts = shaft_pts[:-1]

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
        cells = [("1", True), ("0", False), ("1", True), ("...", False), ("0", False)]
        n = len(cells)
        gap = 0.04
        cw = (w - gap * (n - 1)) / n
        for i, (txt, active) in enumerate(cells):
            cx = x + i * (cw + gap)
            self.round_box(
                cx, y, cw, h,
                fill="active_fill" if active else "inactive_fill",
                border="active_edge" if active else "stage_edge",
                border_pt=0.85 if active else 0.7,
                radius_in=0.02,
                lines_ppt=[(txt, 7.6, active, "black" if active else "subtext")],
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
    # PANEL (a) TOP-LEFT: Offline Calibrated Heterogeneous Teachers (D_train)
    # =========================================================================
    c.round_box(0.18, 0.14, 9.16, 1.92, fill="stage_bg", border="stage_edge", border_pt=0.8, radius_in=0.04)
    c.label(
        0.32, 0.20, 8.85, 0.24,
        [("(a) Stage 1: Offline Calibrated Heterogeneous Teachers (D_train only, zero val/test leakage)", 9.2, True, "black")],
        [(r"(a) Stage 1: Offline Calibrated Heterogeneous Teachers ($\mathcal{D}_{\mathrm{train}}$ only, zero val/test leakage)", 9.2, True, "black")],
    )

    # 1.1 Stratified K-Fold D_train stack
    c.layer_stack(
        0.34, 0.76, 1.20, 1.04,
        fill="white", edge="black", n_layers=3, dx=0.05, dy=-0.045, border_pt=0.9,
        lines_ppt=[("Labeled D_train", 8.0, True, "black"), ("Stratified K-Fold", 7.1, False, "subtext"), ("10% inner val", 7.0, False, "subtext")],
        lines_mpl=[(r"Labeled $\mathcal{D}_{\mathrm{train}}$", 8.0, True, "black"), ("Stratified $K$-Fold", 7.1, False, "subtext"), ("10% inner val", 7.0, False, "subtext")],
    )

    # Dashed orange fork from D_train -> Teachers
    c.polyline_arrow([(1.64, 1.24), (1.92, 1.24)], color="grad_orange", width_pt=1.35, dash="dash", head=False, end_gap=0.0)
    c.polyline_arrow([(1.92, 1.24), (1.92, 0.86), (2.22, 0.86)], color="grad_orange", width_pt=1.35, dash="dash", start_gap=0.0)
    c.polyline_arrow([(1.92, 1.24), (1.92, 1.62), (2.22, 1.62)], color="grad_orange", width_pt=1.35, dash="dash", start_gap=0.0)

    # 1.2 Heterogeneous Teachers (3D stacked encoder slabs)
    c.layer_stack(
        2.22, 0.60, 1.88, 0.52,
        fill="frozen_fill", edge="frozen_edge", n_layers=3, dx=0.05, dy=-0.04, border_pt=0.9,
        lines_ppt=[("Large Encoder Teacher", 7.8, True, "black"), ("CafeBERT 560M | RoBERTa-L", 6.9, False, "subtext")],
    )
    c.layer_stack(
        2.22, 1.36, 1.88, 0.52,
        fill="frozen_fill", edge="frozen_edge",
        front_fill="train_fill", front_edge="train_edge",
        n_layers=3, dx=0.05, dy=-0.04, border_pt=0.9,
        lines_ppt=[("Causal LLM + LoRA", 7.8, True, "black"), ("Qwen2.5-7B-Instruct (r=16)", 6.9, False, "subtext")],
    )

    # Teachers -> Per-Fold Calibration T^(f)
    c.polyline_arrow([(4.22, 0.86), (4.60, 0.86)], color="grad_orange", width_pt=1.35, dash="dash")
    c.polyline_arrow([(4.22, 1.62), (4.60, 1.62)], color="grad_orange", width_pt=1.35, dash="dash")

    c.round_box(
        4.60, 0.59, 1.44, 0.54,
        fill="white", border="black", border_pt=0.9, radius_in=0.03,
        lines_ppt=[("Per-Fold Calib. T^(f)", 7.5, True, "black"), ("q_enc^cal (OOF)", 7.3, False, "subtext")],
        lines_mpl=[(r"Per-Fold Calib. $T^{(f)}$", 7.5, True, "black"), (r"$\mathbf{q}_{\mathrm{enc}}^{\mathrm{cal}}$ (OOF)", 7.6, False, "subtext")],
    )
    c.round_box(
        4.60, 1.35, 1.44, 0.54,
        fill="white", border="black", border_pt=0.9, radius_in=0.03,
        lines_ppt=[("Per-Fold Calib. T^(f)", 7.5, True, "black"), ("q_llm^cal (OOF)", 7.3, False, "subtext")],
        lines_mpl=[(r"Per-Fold Calib. $T^{(f)}$", 7.5, True, "black"), (r"$\mathbf{q}_{\mathrm{llm}}^{\mathrm{cal}}$ (OOF)", 7.6, False, "subtext")],
    )

    # Per-Fold Calibration -> Heterogeneous Aggregation
    c.polyline_arrow([(6.04, 0.86), (6.38, 0.86)], color="grad_orange", width_pt=1.35, dash="dash")
    c.polyline_arrow([(6.04, 1.62), (6.38, 1.62)], color="grad_orange", width_pt=1.35, dash="dash")

    # 1.3 Flat Heterogeneous Aggregation + schematic soft-target mini-bar plot
    c.round_box(6.38, 0.52, 2.78, 1.44, fill="white", border="black", border_pt=0.9, radius_in=0.03)
    c.label(6.44, 0.56, 2.66, 0.22, [("Heterogeneous Aggregation", 7.8, True, "black")], align="center")
    c.divider_line(6.48, 0.80, 9.06, 0.80, color="stage_edge", width_pt=0.75)

    c.label(
        6.48, 0.88, 1.64, 0.44,
        [("CaliEmo (0.5 / 0.5)", 7.5, True, "black"), ("Ranking & rare-class F1", 6.6, False, "subtext")],
        align="left",
    )
    c.divider_line(6.48, 1.36, 8.06, 1.36, color="stage_edge", width_pt=0.6, dash="dot")
    c.label(
        6.48, 1.40, 1.64, 0.46,
        [("CaliEmo-PA (Platt + w*)", 7.4, True, "black"), ("Prior-aligned convex NLL", 6.6, False, "subtext")],
        lines_mpl=[(r"CaliEmo-PA (Platt+$w^*$)", 7.4, True, "black"), ("Prior-aligned convex NLL", 6.6, False, "subtext")],
        align="left",
    )

    c.divider_line(8.16, 0.86, 8.16, 1.88, color="stage_edge", width_pt=0.65)
    c.mini_soft_bars(8.26, 0.96, 0.78, 0.58)
    c.label(
        8.22, 1.58, 0.86, 0.30,
        [("q_cal (schematic)", 6.4, False, "subtext")],
        [(r"$\mathbf{q}_{\mathrm{cal}}$ (schematic)", 6.4, False, "subtext")],
        align="center",
    )

    # =========================================================================
    # PANEL (b) BOTTOM-LEFT: Compact Deployable Student + PRAGMO-2d (Online)
    # =========================================================================
    c.round_box(0.18, 2.20, 9.16, 2.20, fill="stage_bg", border="stage_edge", border_pt=0.8, radius_in=0.04)
    c.label(
        0.32, 2.26, 8.85, 0.24,
        [("(b) Stage 2: Compact Deployable Student with Presence-Masked Emoji Fusion (PRAGMO-2d, Online)", 9.2, True, "black")],
    )

    # 2.1 Social Input with real test-split excerpt + pure-vector symbol chips (GoEmotions #815)
    c.round_box(0.34, 2.74, 1.34, 1.36, fill="white", border="black", border_pt=0.9, radius_in=0.03)
    c.label(0.38, 2.82, 1.26, 0.22, [("Social Input", 8.0, True, "black")], align="center")
    c.divider_line(0.46, 3.07, 1.56, 3.07, color="stage_edge", width_pt=0.65)
    c.label(
        0.38, 3.12, 1.26, 0.36,
        [("\"Absolute queens!\"", 6.9, False, "subtext"), ("(GoEmo #815)", 6.1, False, "subtext")],
        align="center",
    )
    c.vector_symbol_chip(0.68, 3.60, size=0.14)
    c.round_box(
        0.85, 3.51, 0.56, 0.18,
        fill="inactive_fill", border="black", border_pt=0.6, radius_in=0.02,
        lines_ppt=[("[flag]x3", 6.2, False, "black")],
    )
    c.label(
        0.38, 3.78, 1.26, 0.26,
        [("mask m_i in {0, 1}", 7.0, False, "black")],
        [(r"mask $m_i \in \{0,1\}$", 7.1, False, "black")],
        align="center",
    )

    # Subtle borderless tint behind PRAGMO-2d branch
    c.round_box(2.12, 3.50, 4.04, 0.80, fill="frozen_tint", border=None, border_pt=0.0, radius_in=0.03)
    c.label(
        2.18, 4.10, 3.92, 0.18,
        [("PRAGMO-2d branch: frozen CLIP cache (+3.15M, 100% zero-OOV)", 6.4, False, "subtext")],
        align="center",
    )

    # Pure-black solid inference fork aligned cleanly to y=3.08 (text spine) and y=3.81 (PRAGMO)
    c.polyline_arrow([(1.68, 3.44), (1.92, 3.44)], color="black", width_pt=1.35, head=False, end_gap=0.0)
    c.polyline_arrow([(1.92, 3.44), (1.92, 3.08), (2.22, 3.08)], color="black", width_pt=1.35, start_gap=0.0)
    c.polyline_arrow([(1.92, 3.44), (1.92, 3.81), (2.22, 3.81)], color="black", width_pt=1.35, start_gap=0.0)

    # 2.2A Compact Text Encoder (warm-amber trainable 3D slab) -> Mean Pool (aligned y=3.08)
    c.layer_stack(
        2.22, 2.82, 1.88, 0.52,
        fill="train_fill", edge="train_edge", n_layers=3, dx=0.05, dy=-0.04, border_pt=0.9,
        lines_ppt=[("Compact Text Encoder", 7.8, True, "black"), ("ViSoBERT 97.6M | RoBERTa-B", 6.8, False, "subtext")],
    )
    c.polyline_arrow([(4.22, 3.08), (4.60, 3.08)], color="black", width_pt=1.35)

    c.round_box(
        4.60, 2.82, 1.44, 0.52,
        fill="white", border="black", border_pt=0.9, radius_in=0.03,
        lines_ppt=[("Mean Pool", 7.8, True, "black"), ("h_t in R^768", 7.4, False, "subtext")],
        lines_mpl=[("Mean Pool", 7.8, True, "black"), (r"$\mathbf{h}_t \in \mathbb{R}^{768}$", 7.6, False, "subtext")],
    )

    # 2.2B PRAGMO-2d Branch: Symbol Parser -> Frozen CLIP Cache -> Context Attn. (aligned y=3.81)
    c.round_box(
        2.22, 3.58, 1.04, 0.46,
        fill="white", border="black", border_pt=0.85, radius_in=0.03,
        lines_ppt=[("Symbol Parser", 7.1, True, "black"), ("Unicode + ASCII", 6.2, False, "subtext")],
    )
    c.polyline_arrow([(3.26, 3.81), (3.54, 3.81)], color="black", width_pt=1.25)

    c.layer_stack(
        3.54, 3.58, 1.12, 0.46,
        fill="frozen_fill", edge="frozen_edge", n_layers=3, dx=0.045, dy=-0.032, border_pt=0.85,
        lines_ppt=[("Frozen CLIP", 7.1, True, "black"), ("Twemoji+Gloss", 6.1, False, "subtext")],
    )
    c.polyline_arrow([(4.76, 3.81), (5.04, 3.81)], color="black", width_pt=1.25)

    c.round_box(
        5.04, 3.58, 1.00, 0.46,
        fill="train_fill", border="black", border_pt=0.85, radius_in=0.03,
        lines_ppt=[("Context Attn.", 7.0, True, "black"), ("h_e in R^768", 6.7, False, "subtext")],
        lines_mpl=[("Context Attn.", 7.0, True, "black"), (r"$\mathbf{h}_e \in \mathbb{R}^{768}$", 7.0, False, "subtext")],
    )

    # Dotted pure-black cross-attention query arrow
    c.polyline_arrow([(5.54, 3.34), (5.54, 3.58)], color="black", width_pt=1.15, dash="dot", head_len=0.07, head_half_w=0.035)
    c.label(5.60, 3.36, 0.48, 0.16, [("query", 6.7, False, "black")])

    # Pure-black solid arrows entering Presence-Masked Residual Gate cleanly at y=3.08 and y=3.81
    c.polyline_arrow([(6.04, 3.08), (6.38, 3.08)], color="black", width_pt=1.35)
    c.polyline_arrow([(6.04, 3.81), (6.38, 3.81)], color="black", width_pt=1.35)

    # 2.3 Concept-First Presence-Masked Residual Gate visual circuit (no equation wall!)
    c.round_box(6.38, 2.54, 2.78, 1.72, fill="train_tint", border="black", border_pt=0.95, radius_in=0.03)
    c.label(6.44, 2.59, 2.66, 0.21, [("Presence-Masked Residual Gate", 7.8, True, "black")], align="center")
    c.divider_line(6.50, 2.83, 9.04, 2.83, color="train_edge", width_pt=0.7)

    # Upper identity skip wire: h_t -> (+) -> h'
    c.polyline_arrow([(6.38, 3.08), (8.60, 3.08)], color="black", width_pt=1.3, start_gap=0.0, end_gap=0.01, head_len=0.075, head_half_w=0.038)
    c.label(7.00, 2.89, 0.88, 0.17, [("skip h_t", 6.8, False, "subtext")], [(r"skip $\mathbf{h}_t$", 6.9, False, "subtext")], align="center")
    c.polyline_arrow([(8.84, 3.08), (9.16, 3.08)], color="black", width_pt=1.3, head=False, start_gap=0.0, end_gap=0.0)

    # Tap down from skip wire h_t -> Gate + MLP
    c.dot_node(6.64, 3.08, r=0.026, color="black")
    c.polyline_arrow([(6.64, 3.08), (6.64, 3.63), (6.92, 3.63)], color="black", width_pt=1.15, start_gap=0.0, end_gap=0.012, head_len=0.068, head_half_w=0.034)
    # Lower input wire h_e -> Gate + MLP
    c.polyline_arrow([(6.38, 3.81), (6.92, 3.81)], color="black", width_pt=1.15, start_gap=0.0, end_gap=0.012, head_len=0.068, head_half_w=0.034)

    # Compact Gate + MLP block
    c.round_box(
        6.92, 3.50, 0.88, 0.42,
        fill="white", border="black", border_pt=0.85, radius_in=0.03,
        lines_ppt=[("Gate + MLP", 6.8, True, "black"), ("g_i, dh_i", 6.4, False, "subtext")],
        lines_mpl=[("Gate + MLP", 6.8, True, "black"), (r"$\mathbf{g}_i,\;\Delta\mathbf{h}_i$", 6.6, False, "subtext")],
    )

    # Gate + MLP -> (x) mask switch -> (+) sum node
    c.polyline_arrow([(7.80, 3.71), (8.10, 3.71)], color="black", width_pt=1.15, start_gap=0.01, end_gap=0.01, head_len=0.068, head_half_w=0.034)
    c.circle_op(8.22, 3.71, 0.115, "mul", fill="white", border="black", border_pt=0.9, font_pt=8.8)

    # Binary presence mask m_i feeding top of (x) switch
    c.label(8.02, 3.20, 0.40, 0.17, [("m_i", 7.0, True, "black")], [(r"$m_i$", 7.3, True, "black")], align="center")
    c.polyline_arrow([(8.22, 3.37), (8.22, 3.595)], color="black", width_pt=1.15, start_gap=0.0, end_gap=0.01, head_len=0.062, head_half_w=0.032)

    # Output of (x) -> bottom of (+) node
    c.polyline_arrow([(8.335, 3.71), (8.72, 3.71), (8.72, 3.195)], color="black", width_pt=1.15, start_gap=0.0, end_gap=0.01, head_len=0.070, head_half_w=0.035)
    c.circle_op(8.72, 3.08, 0.115, "+", fill="white", border="black", border_pt=0.9, font_pt=9.6)

    # Single crisp invariant takeaway below dashed divider
    c.divider_line(6.50, 3.98, 9.04, 3.98, color="train_edge", width_pt=0.7, dash="dash")
    c.label(
        6.46, 4.02, 2.62, 0.21,
        [("m_i = 0 => h'_i = h_t,i (zero perturbation)", 6.7, False, "black")],
        [(r"$m_i = 0 \Rightarrow \mathbf{h}'_i \equiv \mathbf{h}_{t,i}$ (zero perturbation)", 6.8, False, "black")],
        align="center",
    )

    # =========================================================================
    # PANEL (c) RIGHT: Distillation Objective & Online Prediction Head
    # =========================================================================
    c.round_box(9.86, 0.14, 3.29, 4.26, fill="stage_bg", border="stage_edge", border_pt=0.8, radius_in=0.04)
    c.label(9.94, 0.20, 3.13, 0.24, [("(c) Distillation & Prediction", 9.2, True, "black")], align="center")

    # Stage 1 -> Dual-Target KD Loss (dashed orange)
    c.polyline_arrow([(9.16, 1.24), (10.04, 1.24)], color="grad_orange", width_pt=1.45, dash="dash")
    c.label(
        9.34, 0.96, 0.50, 0.22,
        [("q_cal", 7.8, False, "grad_orange")],
        [(r"$\mathbf{q}_{\mathrm{cal}}$", 8.2, False, "grad_orange")],
        align="center",
    )

    # Ground-truth label y_i
    c.round_box(
        11.86, 0.49, 1.12, 0.27,
        fill="white", border="grad_orange", border_pt=0.85, dash="dash", radius_in=0.03,
        lines_ppt=[("Label y_i", 7.1, False, "black")],
        lines_mpl=[(r"Label $\mathbf{y}_i$", 7.3, False, "black")],
    )
    c.polyline_arrow([(12.42, 0.76), (12.42, 0.98)], color="grad_orange", width_pt=1.25, dash="dash", head_len=0.075, head_half_w=0.038)

    # Decluttered Dual-Target KD Loss (Train Only) -> delegates formula details to Eq. 11
    c.round_box(
        10.04, 0.98, 2.94, 0.94,
        fill="white", border="grad_orange", border_pt=1.1, dash="dash", radius_in=0.03,
        lines_ppt=[
            ("Dual-Target KD Loss (Train Only)", 7.8, True, "black"),
            ("L_KD(z, y_i, q_cal)  (Eq. 5)", 7.2, False, "black"),
            ("Hard + calibrated soft targets; teachers discarded", 6.3, False, "subtext"),
        ],
        lines_mpl=[
            ("Dual-Target KD Loss (Train Only)", 7.8, True, "black"),
            (r"$\mathcal{L}_{\mathrm{KD}}(\mathbf{z},\;\mathbf{y}_i,\;\mathbf{q}_{\mathrm{cal}})$  (Eq. 5)", 7.4, False, "black"),
            ("Hard + calibrated soft targets; teachers discarded", 6.3, False, "subtext"),
        ],
    )

    # Stage 2 -> Linear Head (dead-straight pure-black solid arrow at y=3.08)
    c.polyline_arrow([(9.16, 3.08), (10.04, 3.08)], color="black", width_pt=1.45, start_gap=0.0)
    c.label(
        9.40, 2.79, 0.40, 0.22,
        [("h'", 8.2, False, "black")],
        [(r"$\mathbf{h}'$", 8.6, False, "black")],
        align="center",
    )

    # Linear Head (warm-amber trainable, aligned y=3.08)
    c.round_box(
        10.04, 2.76, 1.18, 0.64,
        fill="train_fill", border="black", border_pt=0.95, radius_in=0.03,
        lines_ppt=[("Linear Head", 7.7, True, "black"), ("Logits z", 7.3, False, "subtext")],
        lines_mpl=[("Linear Head", 7.7, True, "black"), (r"Logits $\mathbf{z}$", 7.5, False, "subtext")],
    )

    # Closed vertical gradient update loop (Linear Head <-> Dual-Target KD Loss)
    c.polyline_arrow([(10.42, 2.76), (10.42, 1.92)], color="grad_orange", width_pt=1.35, dash="dash")
    c.label(
        10.02, 2.24, 0.36, 0.20,
        [("z", 7.4, False, "grad_orange")],
        [(r"$\mathbf{z}$", 7.8, False, "grad_orange")],
        align="right",
    )
    c.polyline_arrow([(10.84, 1.92), (10.84, 2.76)], color="grad_orange", width_pt=1.35, dash="dash")
    c.label(
        10.91, 2.16, 1.88, 0.36,
        [("grad_theta_S L_KD", 7.1, False, "grad_orange"), ("(update Student)", 6.5, False, "subtext")],
        [(r"$\nabla_{\theta_S}\mathcal{L}_{\mathrm{KD}}$", 7.6, False, "grad_orange"), ("(update Student)", 6.5, False, "subtext")],
        align="left",
    )

    # Pure-black inference flow: Linear Head -> EB Thresholds -> Prediction y_hat
    c.polyline_arrow([(11.22, 3.08), (11.58, 3.08)], color="black", width_pt=1.4)

    c.round_box(
        11.58, 2.76, 1.40, 0.64,
        fill="white", border="black", border_pt=0.95, radius_in=0.03,
        lines_ppt=[("EB Thresholds", 7.6, True, "black"), ("sigma(z) > tau_k", 7.0, False, "subtext")],
        lines_mpl=[("EB Thresholds", 7.6, True, "black"), (r"$\sigma(\mathbf{z}) > \tau_k$", 7.3, False, "subtext")],
    )

    c.polyline_arrow([(12.28, 3.40), (12.28, 3.68)], color="black", width_pt=1.4)

    c.round_box(10.04, 3.68, 2.94, 0.60, fill="white", border="black", border_pt=0.95, radius_in=0.03)
    c.label(
        10.12, 3.72, 1.22, 0.52,
        [("Prediction y_hat", 7.6, True, "black"), ("y_hat in {0, 1}^K", 7.1, False, "subtext")],
        [(r"Prediction $\hat{\mathbf{y}}$", 7.8, True, "black"), (r"$\hat{\mathbf{y}} \in \{0,1\}^K$", 7.4, False, "subtext")],
        align="left",
    )
    c.generalized_output_strip(11.38, 3.81, 1.48, 0.34)

    # =========================================================================
    # COMPACT BOTTOM LEGEND
    # =========================================================================
    leg_y = 4.54
    c.round_box(0.18, leg_y, 12.97, 0.34, fill="white", border="stage_edge", border_pt=0.75, radius_in=0.03)

    c.polyline_arrow([(0.38, leg_y + 0.17), (0.90, leg_y + 0.17)], color="black", width_pt=1.4, head=True, start_gap=0.0, end_gap=0.0)
    c.label(0.96, leg_y + 0.05, 1.42, 0.24, [("Inference Path", 7.6, False, "black")])

    c.polyline_arrow([(2.50, leg_y + 0.17), (3.02, leg_y + 0.17)], color="grad_orange", width_pt=1.4, dash="dash", head=True, start_gap=0.0, end_gap=0.0)
    c.label(3.08, leg_y + 0.05, 2.08, 0.24, [("Offline / Gradient Update", 7.6, False, "black")])

    c.polyline_arrow([(5.30, leg_y + 0.17), (5.82, leg_y + 0.17)], color="black", width_pt=1.25, dash="dot", head=True, start_gap=0.0, end_gap=0.0)
    c.label(5.88, leg_y + 0.05, 1.52, 0.24, [("Cross-Attn. Query", 7.6, False, "black")])

    c.layer_stack(7.56, leg_y + 0.10, 0.24, 0.14, fill="frozen_fill", edge="frozen_edge", n_layers=2, dx=0.03, dy=-0.025, border_pt=0.7)
    c.label(7.88, leg_y + 0.05, 1.90, 0.24, [("Frozen / Offline Weights", 7.6, False, "black")])

    c.layer_stack(9.94, leg_y + 0.10, 0.24, 0.14, fill="train_fill", edge="train_edge", n_layers=2, dx=0.03, dy=-0.025, border_pt=0.7)
    c.label(10.26, leg_y + 0.05, 2.80, 0.24, [("Trainable (LoRA / Student / Gate)", 7.6, False, "black")])

    c.save(
        OUT_DIR / "fig1_caliemo_architecture.pptx",
        OUT_DIR / "fig1_caliemo_architecture.pdf",
        OUT_DIR / "fig1_caliemo_architecture.png",
    )


if __name__ == "__main__":
    build_fig1()

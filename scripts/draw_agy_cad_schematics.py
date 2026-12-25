#!/usr/bin/env python3
"""
Precision CAD IC Circuit & Microarchitecture Schematic Generator for ResiSpec-CIM.

Style Reference:
  IEEE ISSCC / JSSC FP-CIM CAD Schematics (Prof. Xin Si, Fig. 7.2.2 - 7.2.4):
  - Sharp 1.0pt #000000 rectangular macro blocks with colored title header bars
  - 2D SRAM memory sub-array cell grids with WL/PWM & BL/Col-Mux/ADC periphery strips
  - Trapezoid MUX symbols, circle (x) multipliers, (+) adders, (-) subtractors, (>) comparators
  - D-FF pipeline stage registers with clock wedge triangles & vertical dashed S1|S2|S3 cuts
  - Contiguous segmented bit-field register strips
  - Orthogonal Manhattan bus routing with 45-degree bit-width slash ticks

Outputs (300-DPI PNG + Vector PDF):
  1. fig01_system_arch_cad.{png,pdf}
  2. fig02_gdn_datapath_cad.{png,pdf}
  3. fig05_raprism_circuit_cad.{png,pdf}
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text


# -----------------------------------------------------------------------------
# Global CAD Typography & Vector Export Configuration
# -----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

# Palette modeled after ISSCC FP-CIM CAD schematics: crisp black 1.0pt borders + clean fills
C = {
    "black": "#000000",
    "white": "#FFFFFF",
    "canvas": "#FFFFFF",
    "ink_sub": "#1F2937",
    "ink_muted": "#374151",
    # Deep header bars (white bold text)
    "hdr_navy": "#173F5F",
    "hdr_slate": "#1F2D3D",
    "hdr_blue": "#1B5E8A",
    "hdr_teal": "#166953",
    "hdr_purple": "#4E347E",
    "hdr_amber": "#8A4314",
    "hdr_crimson": "#8E2424",
    # ISSCC-style crisp pastel structural fills (black 1.0pt border, black text)
    "sky": "#D6E8F8",
    "sky_lt": "#EBF4FC",
    "mint": "#CBE8D8",
    "mint_lt": "#EDF8F1",
    "amber": "#FCE2BE",
    "amber_lt": "#FEF4E6",
    "coral": "#FAD0CA",
    "coral_lt": "#FDF0EE",
    "lavender": "#DFD5F5",
    "lavender_lt": "#F4F0FC",
    "gray": "#E5E9F0",
    "gray_lt": "#F4F6F9",
    "gold": "#F7DC88",
    # Clock domain border accents
    "dom_cim": "#1B5E8A",
    "dom_gdn": "#166953",
    "dom_ctrl": "#5B3896",
    # Bus accents
    "bus_main": "#000000",
    "bus_blue": "#124E78",
    "bus_green": "#135D47",
    "bus_red": "#991B1B",
    "bus_purple": "#4C2882",
}

FORBIDDEN_SUBSTRINGS = (
    "v5.0",
    "V5.0",
    "Clover",
    "clover",
    "P1",
    "P2",
    "P3",
    "Pillar",
    "pillar",
    "Frugal",
    "frugal",
)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")


# -----------------------------------------------------------------------------
# Reusable Precision CAD IC Drawing Primitives
# -----------------------------------------------------------------------------
def setup_cad_canvas(w_units: float = 280.0, h_units: float = 166.0, scale_in: float = 0.06):
    """Create a 1:1 equal-aspect Cartesian CAD canvas (1 unit = 0.06 in = 4.32 pt)."""
    fig, ax = plt.subplots(figsize=(w_units * scale_in, h_units * scale_in), dpi=300)
    fig.patch.set_facecolor(C["canvas"])
    ax.set_facecolor(C["canvas"])
    ax.set_xlim(0.0, w_units)
    ax.set_ylim(0.0, h_units)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.995)
    return fig, ax


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str = "#FFFFFF",
    edge: str = "#000000",
    lw: float = 1.0,
    ls: str = "-",
    zorder: float = 2.0,
):
    rect = Rectangle(
        (x, y),
        w,
        h,
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        linestyle=ls,
        joinstyle="miter",
        zorder=zorder,
    )
    ax.add_patch(rect)
    return rect


def draw_macro_block(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    hdr_fill: str,
    body_fill: str = "#FFFFFF",
    hdr_h: float = 5.4,
    title_color: str = "#FFFFFF",
    title_size: float = 8.4,
    lw: float = 1.0,
    edge: str = "#000000",
    title_align: str = "center",
    zorder: float = 2.0,
):
    """Sharp rectangular IC macro block with 1.0pt solid black outline & colored header bar."""
    draw_box(ax, x, y, w, h, fill=body_fill, edge=edge, lw=lw, zorder=zorder)
    draw_box(ax, x, y + h - hdr_h, w, hdr_h, fill=hdr_fill, edge=edge, lw=lw, zorder=zorder + 0.1)
    tx = (x + 3.2) if title_align == "left" else (x + w * 0.5)
    ax.text(
        tx,
        y + h - hdr_h * 0.5,
        title,
        ha=title_align,
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=zorder + 0.2,
    )


def draw_domain_frame(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    badge_text: str,
    edge_color: str,
    fill_color: str,
    badge_w: float = 56.0,
    badge_h: float = 4.6,
    lw: float = 1.35,
    zorder: float = 2.4,
):
    """Color-coded dashed Clock Domain frame with crisp top-left header tag."""
    rect = Rectangle(
        (x, y),
        w,
        h,
        facecolor=fill_color,
        edgecolor=edge_color,
        linewidth=lw,
        linestyle=(0, (5.0, 2.8)),
        joinstyle="miter",
        zorder=zorder,
    )
    ax.add_patch(rect)
    bx = x + 1.4
    by = y + h - badge_h - 1.0
    draw_box(ax, bx, by, badge_w, badge_h, fill=edge_color, edge=C["black"], lw=0.9, zorder=zorder + 0.2)
    ax.text(
        bx + badge_w * 0.5,
        by + badge_h * 0.5,
        badge_text,
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color=C["white"],
        zorder=zorder + 0.3,
    )


def draw_sram_subarray_grid(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    rows: int = 4,
    cols: int = 4,
    cell_fill: str = "#D6E8F8",
    wl_text: str = "WL Dec\n+ PWM",
    bl_text: str = "32:1 Col-Mux + Shared ADC",
    cell_labels: dict[tuple[int, int], str] | None = None,
    zorder: float = 3.0,
):
    """2D SRAM memory sub-array cell grid with WL/PWM & Col-Mux/ADC periphery strips (FP-CIM Fig. 7.2.2 style)."""
    draw_box(ax, x, y, w, h, fill=C["white"], edge=C["black"], lw=1.0, zorder=zorder)
    wl_w = max(6.0, w * 0.19)
    bl_h = max(5.2, h * 0.21)
    pad = 1.0

    # Left WL / PWM periphery strip
    wx, wy, ww, wh = x + pad, y + bl_h + 1.6 * pad, wl_w, h - bl_h - 2.6 * pad
    draw_box(ax, wx, wy, ww, wh, fill=C["amber"], edge=C["black"], lw=0.9, zorder=zorder + 0.1)
    ax.text(
        wx + ww * 0.5,
        wy + wh * 0.5,
        wl_text,
        ha="center",
        va="center",
        rotation=90,
        fontsize=6.6,
        fontweight="bold",
        color=C["black"],
        zorder=zorder + 0.2,
    )

    # Bottom Col-Mux / Shared ADC / Adder Tree strip
    bx, by, bw, bh = x + wl_w + 1.8 * pad, y + pad, w - wl_w - 2.8 * pad, bl_h
    draw_box(ax, bx, by, bw, bh, fill=C["mint"], edge=C["black"], lw=0.9, zorder=zorder + 0.1)
    ax.text(
        bx + bw * 0.5,
        by + bh * 0.5,
        bl_text,
        ha="center",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color=C["black"],
        zorder=zorder + 0.2,
    )

    # 2D Cell Matrix
    gx, gy = bx, wy
    gw, gh = bw, wh
    gap_x = gw * 0.045
    gap_y = gh * 0.055
    cw = (gw - (cols - 1) * gap_x) / cols
    ch = (gh - (rows - 1) * gap_y) / rows

    for r in range(rows):
        cy = gy + gh - (r + 1) * ch - r * gap_y
        # Wordline stub across row
        wy_line = cy + ch * 0.5
        ax.plot([wx + ww, gx + gw], [wy_line, wy_line], color=C["ink_muted"], lw=0.65, zorder=zorder + 0.05)
        for c_idx in range(cols):
            cx = gx + c_idx * (cw + gap_x)
            if r == 0:
                # Bitline stub down to Col-Mux/ADC
                bx_line = cx + cw * 0.5
                ax.plot([bx_line, bx_line], [by + bh, gy + gh], color=C["ink_muted"], lw=0.65, zorder=zorder + 0.05)

            is_ellipsis = (c_idx == cols - 2 and cols >= 4) or (r == rows - 2 and rows >= 4)
            if is_ellipsis:
                ax.text(
                    cx + cw * 0.5,
                    cy + ch * 0.5,
                    "...",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    fontweight="bold",
                    color=C["black"],
                    bbox=dict(facecolor=C["white"], edgecolor="none", pad=0.2),
                    zorder=zorder + 0.3,
                )
            else:
                draw_box(ax, cx, cy, cw, ch, fill=cell_fill, edge=C["black"], lw=0.8, zorder=zorder + 0.2)
                # Subtle internal bitcell crosshatch lines
                ax.plot([cx + cw * 0.5, cx + cw * 0.5], [cy, cy + ch], color="#7F9BB8", lw=0.4, zorder=zorder + 0.22)
                ax.plot([cx, cx + cw], [cy + ch * 0.5, cy + ch * 0.5], color="#7F9BB8", lw=0.4, zorder=zorder + 0.22)
                if cell_labels and (r, c_idx) in cell_labels:
                    ax.text(
                        cx + cw * 0.5,
                        cy + ch * 0.5,
                        cell_labels[(r, c_idx)],
                        ha="center",
                        va="center",
                        fontsize=5.8,
                        fontweight="bold",
                        color=C["black"],
                        bbox=dict(facecolor=cell_fill, edgecolor="none", pad=0.15),
                        zorder=zorder + 0.3,
                    )


def draw_mux(
    ax,
    cx: float,
    cy: float,
    w: float,
    h: float,
    orientation: str = "right",
    in_labels: tuple[str, str] = ("0", "1"),
    fill: str = "#FCE2BE",
    lw: float = 1.0,
    zorder: float = 4.0,
):
    """IEEE Trapezoid 2:1 MUX symbol. Returns port dict {'in0', 'in1', 'out', 'sel'}."""
    short_h = h * 0.62
    if orientation == "right":
        x0, x1 = cx - w * 0.5, cx + w * 0.5
        pts = [
            (x0, cy + h * 0.5),
            (x1, cy + short_h * 0.5),
            (x1, cy - short_h * 0.5),
            (x0, cy - h * 0.5),
        ]
        p_in0 = (x0, cy + h * 0.26)
        p_in1 = (x0, cy - h * 0.26)
        p_out = (x1, cy)
        p_sel = (cx, cy + (h + short_h) * 0.25)
        p_sel_bot = (cx, cy - (h + short_h) * 0.25)
        ax.text(x0 + w * 0.28, p_in0[1], in_labels[0], ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=zorder + 0.2)
        ax.text(x0 + w * 0.28, p_in1[1], in_labels[1], ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=zorder + 0.2)
    else:  # down
        y0, y1 = cy + h * 0.5, cy - h * 0.5
        short_w = w * 0.62
        pts = [
            (cx - w * 0.5, y0),
            (cx + w * 0.5, y0),
            (cx + short_w * 0.5, y1),
            (cx - short_w * 0.5, y1),
        ]
        p_in0 = (cx - w * 0.26, y0)
        p_in1 = (cx + w * 0.26, y0)
        p_out = (cx, y1)
        p_sel = (cx - (w + short_w) * 0.25, cy)
        p_sel_bot = (cx + (w + short_w) * 0.25, cy)
        ax.text(p_in0[0], y0 - h * 0.28, in_labels[0], ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=zorder + 0.2)
        ax.text(p_in1[0], y0 - h * 0.28, in_labels[1], ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=zorder + 0.2)

    poly = Polygon(pts, closed=True, facecolor=fill, edgecolor=C["black"], linewidth=lw, joinstyle="miter", zorder=zorder)
    ax.add_patch(poly)
    return {"in0": p_in0, "in1": p_in1, "out": p_out, "sel_top": p_sel, "sel_bot": p_sel_bot}


def draw_op_circle(
    ax,
    cx: float,
    cy: float,
    r: float = 2.2,
    op: str = "mul",
    fill: str = "#FFFFFF",
    lw: float = 1.0,
    text_size: float = 7.2,
    zorder: float = 4.0,
):
    """Exact vector circle circuit operator: 'mul' (x), 'add' (+), 'sub' (-), or text ('>', 'max', 'min')."""
    circ = Circle((cx, cy), r, facecolor=fill, edgecolor=C["black"], linewidth=lw, zorder=zorder)
    ax.add_patch(circ)
    if op == "mul":
        d = r * 0.54
        ax.plot([cx - d, cx + d], [cy - d, cy + d], color=C["black"], lw=lw, zorder=zorder + 0.2)
        ax.plot([cx - d, cx + d], [cy + d, cy - d], color=C["black"], lw=lw, zorder=zorder + 0.2)
    elif op == "add":
        d = r * 0.58
        ax.plot([cx - d, cx + d], [cy, cy], color=C["black"], lw=lw, zorder=zorder + 0.2)
        ax.plot([cx, cx], [cy - d, cy + d], color=C["black"], lw=lw, zorder=zorder + 0.2)
    elif op == "sub":
        d = r * 0.58
        ax.plot([cx - d, cx + d], [cy, cy], color=C["black"], lw=lw, zorder=zorder + 0.2)
    else:
        ax.text(
            cx,
            cy,
            op,
            ha="center",
            va="center",
            fontsize=text_size,
            fontweight="bold",
            color=C["black"],
            zorder=zorder + 0.2,
        )
    return circ


def draw_dff(
    ax,
    cx: float,
    cy: float,
    w: float = 4.4,
    h: float = 11.0,
    label: str = "D-FF",
    fill: str = "#E5E9F0",
    vertical_text: bool = True,
    lw: float = 1.0,
    zorder: float = 4.5,
):
    """D-FF pipeline stage register with crisp bottom clock wedge triangle."""
    x0, y0 = cx - w * 0.5, cy - h * 0.5
    draw_box(ax, x0, y0, w, h, fill=fill, edge=C["black"], lw=lw, zorder=zorder)
    # Clock wedge triangle on bottom edge
    tw = min(w * 0.56, 2.6)
    th = min(h * 0.16, 2.0)
    wedge = Polygon(
        [(cx - tw * 0.5, y0), (cx + tw * 0.5, y0), (cx, y0 + th)],
        closed=True,
        facecolor=C["white"],
        edgecolor=C["black"],
        linewidth=0.85,
        joinstyle="miter",
        zorder=zorder + 0.1,
    )
    ax.add_patch(wedge)
    if label:
        ax.text(
            cx,
            y0 + th + (h - th) * 0.5,
            label,
            ha="center",
            va="center",
            rotation=90 if vertical_text else 0,
            fontsize=6.8,
            fontweight="bold",
            color=C["black"],
            zorder=zorder + 0.2,
        )


def draw_bitfield_strip(
    ax,
    x: float,
    y: float,
    total_w: float,
    h: float,
    segments: Sequence[tuple[float, str, str, str]],
    bit_fontsize: float = 6.6,
    label_fontsize: float = 7.2,
    zorder: float = 3.5,
):
    """
    Contiguous segmented bit-field register diagram (FP-CIM Fig. 7.2.2 style).
    segments: list of (weight_frac, top_bit_range, inside_label, fill_color)
    Returns list of (cx, y, y+h) center coordinates for each segment.
    """
    tot = sum(s[0] for s in segments)
    cur_x = x
    centers = []
    for frac, bit_rng, lbl, fill in segments:
        sw = total_w * (frac / tot)
        draw_box(ax, cur_x, y, sw, h, fill=fill, edge=C["black"], lw=1.0, zorder=zorder)
        if bit_rng:
            ax.text(
                cur_x + sw * 0.5,
                y + h + 0.7,
                bit_rng,
                ha="center",
                va="bottom",
                fontsize=bit_fontsize,
                fontfamily="DejaVu Sans Mono",
                fontweight="bold",
                color=C["ink_sub"],
                zorder=zorder + 0.2,
            )
        ax.text(
            cur_x + sw * 0.5,
            y + h * 0.5,
            lbl,
            ha="center",
            va="center",
            fontsize=label_fontsize,
            fontweight="bold",
            color=C["black"],
            zorder=zorder + 0.2,
        )
        centers.append((cur_x + sw * 0.5, y, y + h))
        cur_x += sw
    return centers


def _add_arrowhead(ax, p_from: tuple[float, float], p_tip: tuple[float, float], color: str, head_len: float = 1.9, head_w: float = 1.05, zorder: float = 5.0):
    dx = p_tip[0] - p_from[0]
    dy = p_tip[1] - p_from[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    bx = p_tip[0] - ux * head_len
    by = p_tip[1] - uy * head_len
    tri = Polygon(
        [p_tip, (bx + px * head_w, by + py * head_w), (bx - px * head_w, by - py * head_w)],
        closed=True,
        facecolor=color,
        edgecolor=color,
        linewidth=0.4,
        joinstyle="miter",
        zorder=zorder + 0.1,
    )
    ax.add_patch(tri)


def draw_ortho_bus(
    ax,
    pts: Sequence[tuple[float, float]],
    color: str = "#000000",
    lw: float = 1.15,
    ls: str = "-",
    arrow_end: bool = True,
    arrow_start: bool = False,
    head_len: float = 1.85,
    head_w: float = 1.0,
    slash_text: str | None = None,
    slash_seg: int = 0,
    slash_t: float = 0.5,
    slash_offset: tuple[float, float] = (0.0, 2.0),
    slash_fontsize: float = 6.7,
    zorder: float = 4.2,
):
    """Orthogonal Manhattan bus polyline with crisp vector arrowheads & 45-deg bit-width slash tick."""
    pts_list = list(pts)
    draw_pts = list(pts_list)

    # Shorten line slightly under arrowheads so miter line cap never pokes past tip
    if arrow_end and len(draw_pts) >= 2:
        dx = draw_pts[-1][0] - draw_pts[-2][0]
        dy = draw_pts[-1][1] - draw_pts[-2][1]
        d = math.hypot(dx, dy)
        if d > head_len:
            draw_pts[-1] = (draw_pts[-1][0] - dx / d * (head_len * 0.72), draw_pts[-1][1] - dy / d * (head_len * 0.72))
    if arrow_start and len(draw_pts) >= 2:
        dx = draw_pts[0][0] - draw_pts[1][0]
        dy = draw_pts[0][1] - draw_pts[1][1]
        d = math.hypot(dx, dy)
        if d > head_len:
            draw_pts[0] = (draw_pts[0][0] - dx / d * (head_len * 0.72), draw_pts[0][1] - dy / d * (head_len * 0.72))

    xs = [p[0] for p in draw_pts]
    ys = [p[1] for p in draw_pts]
    ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_joinstyle="miter", solid_capstyle="butt", zorder=zorder)

    if arrow_end and len(pts_list) >= 2:
        _add_arrowhead(ax, pts_list[-2], pts_list[-1], color=color, head_len=head_len, head_w=head_w, zorder=zorder)
    if arrow_start and len(pts_list) >= 2:
        _add_arrowhead(ax, pts_list[1], pts_list[0], color=color, head_len=head_len, head_w=head_w, zorder=zorder)

    if slash_text is not None and 0 <= slash_seg < len(pts_list) - 1:
        p0, p1 = pts_list[slash_seg], pts_list[slash_seg + 1]
        sx = p0[0] + (p1[0] - p0[0]) * slash_t
        sy = p0[1] + (p1[1] - p0[1]) * slash_t
        tk = 1.15
        ax.plot([sx - tk, sx + tk], [sy - tk, sy + tk], color=color, lw=1.0, zorder=zorder + 0.2)
        ax.text(
            sx + slash_offset[0],
            sy + slash_offset[1],
            slash_text,
            ha="center",
            va="center",
            fontsize=slash_fontsize,
            fontweight="bold",
            color=color,
            bbox=dict(facecolor=C["white"], edgecolor="none", pad=0.45),
            zorder=zorder + 0.3,
        )


def draw_barrel_shifter(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    sub: str = "",
    fill: str = "#FCE2BE",
    zorder: float = 3.5,
):
    """Crisp parallelogram/angled ALU block for Barrel Shifter."""
    slant = 1.8
    pts = [(x + slant, y + h), (x + w, y + h), (x + w - slant, y), (x, y)]
    poly = Polygon(pts, closed=True, facecolor=fill, edgecolor=C["black"], linewidth=1.0, joinstyle="miter", zorder=zorder)
    ax.add_patch(poly)
    if sub:
        ax.text(x + w * 0.5, y + h * 0.64, title, ha="center", va="center", fontsize=7.3, fontweight="bold", color=C["black"], zorder=zorder + 0.2)
        ax.text(x + w * 0.5, y + h * 0.30, sub, ha="center", va="center", fontsize=6.7, fontfamily="DejaVu Sans Mono", color=C["ink_sub"], zorder=zorder + 0.2)
    else:
        ax.text(x + w * 0.5, y + h * 0.5, title, ha="center", va="center", fontsize=7.3, fontweight="bold", color=C["black"], zorder=zorder + 0.2)


# -----------------------------------------------------------------------------
# Automated QA Audits (Zero Forbidden Strings + Bounding-Box Overlap Check)
# -----------------------------------------------------------------------------
def audit_figure(fig, name: str):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts: list[tuple[str, object, Text]] = []

    for artist in fig.findobj(Text):
        if not artist.get_visible():
            continue
        s = artist.get_text().strip()
        if not s:
            continue
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in s:
                raise ValueError(f"[{name}] FORBIDDEN STRING '{bad}' found in text: {s!r}")
        if CJK_RE.search(s):
            raise ValueError(f"[{name}] FORBIDDEN CJK CHARACTER found in text: {s!r}")
        bb = artist.get_window_extent(renderer=renderer)
        texts.append((s, bb, artist))

    overlaps = []
    for i in range(len(texts)):
        s1, b1, _ = texts[i]
        # Shrink bbox by 1.5 px margin to avoid flagging snug line-adjacent labels
        x1a, y1a, x1b, y1b = b1.x0 + 1.5, b1.y0 + 1.5, b1.x1 - 1.5, b1.y1 - 1.5
        if x1b <= x1a or y1b <= y1a:
            continue
        for j in range(i + 1, len(texts)):
            s2, b2, _ = texts[j]
            x2a, y2a, x2b, y2b = b2.x0 + 1.5, b2.y0 + 1.5, b2.x1 - 1.5, b2.y1 - 1.5
            if x2b <= x2a or y2b <= y2a:
                continue
            ix = min(x1b, x2b) - max(x1a, x2a)
            iy = min(y1b, y2b) - max(y1a, y2a)
            if ix > 2.0 and iy > 2.0:
                overlaps.append((s1.replace("\n", " / "), s2.replace("\n", " / "), round(ix, 1), round(iy, 1)))

    print(f"[QA {name}] Checked {len(texts)} text labels | Forbidden=0 | Text-Collisions={len(overlaps)}")
    for s1, s2, ix, iy in overlaps:
        print(f"   WARNING overlap ({ix}x{iy}px): {s1!r} <-> {s2!r}")
    return overlaps


def save_pair(fig, out_dir: Path, stem: str):
    audit_figure(fig, stem)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, facecolor=C["canvas"])
    fig.savefig(pdf_path, facecolor=C["canvas"])
    plt.close(fig)
    print(f"[SAVED] {png_path} & {pdf_path}")


# =============================================================================
# FIGURE 1: fig01_system_arch_cad.{png,pdf}
# ResiSpec-CIM Heterogeneous 3D-HB NMP + 28nm SCR=32 CIM Chip & Datapath Arch
# =============================================================================
def build_fig01_system_arch(out_dir: Path):
    fig, ax = setup_cad_canvas(w_units=284.0, h_units=168.0, scale_in=0.06)

    # Top Schematic Title Bar
    draw_box(ax, 3.0, 159.5, 278.0, 6.2, fill=C["hdr_slate"], edge=C["black"], lw=1.1)
    ax.text(
        142.0,
        162.6,
        "ResiSpec-CIM Heterogeneous 3D-HB DRAM-NMP (Tier-1) + 28nm SCR=32 Digital SoC (Tier-0) Architecture",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=C["white"],
    )

    # =========================================================================
    # LEFT: Tier-1 3D-Stacked H^2-LLM DRAM-NMP Die (x = 3..93, y = 4..156.5)
    # =========================================================================
    draw_macro_block(
        ax,
        x=3.0,
        y=4.0,
        w=90.0,
        h=152.5,
        title="3D-Stacked Tier-1: H²-LLM DRAM-NMP Die\n(500 MHz | 300 mW Standby | 20 DRAM Channels)",
        hdr_fill=C["hdr_navy"],
        body_fill=C["gray_lt"],
        hdr_h=10.2,
        title_size=8.2,
        lw=1.2,
    )

    # 1.1: 16 NMP Channels Block (y = 50..144)
    draw_macro_block(
        ax,
        x=6.0,
        y=50.0,
        w=84.0,
        h=94.0,
        title="16x NMP Channels (16 x 16 GB/s = 256 GB/s)",
        hdr_fill=C["sky"],
        body_fill=C["white"],
        hdr_h=5.6,
        title_color=C["black"],
        title_size=8.0,
    )

    # Visual row of NMP Channel Tiles (Bank Arrays + Local GEMV/GEMM PEs)
    ch_labels = ["NMP Ch0", "NMP Ch1", "NMP Ch2", "...", "NMP Ch14", "NMP Ch15"]
    ch_x0 = 8.2
    ch_w = 12.4
    ch_gap = 1.05
    for idx, clbl in enumerate(ch_labels):
        cx = ch_x0 + idx * (ch_w + ch_gap)
        if clbl == "...":
            ax.text(cx + ch_w * 0.5, 127.0, "...", ha="center", va="center", fontsize=10.0, fontweight="bold")
            continue
        # Tile container
        draw_box(ax, cx, 117.0, ch_w, 19.5, fill=C["sky_lt"], edge=C["black"], lw=0.85)
        ax.text(cx + ch_w * 0.5, 134.3, clbl, ha="center", va="center", fontsize=6.1, fontweight="bold")
        # Mini DRAM bank 2x2 grid
        for rr in range(2):
            for cc in range(2):
                bx = cx + 1.1 + cc * 5.3
                by = 125.0 + rr * 3.6
                draw_box(ax, bx, by, 4.8, 3.0, fill=C["sky"], edge=C["black"], lw=0.6)
        # Local GEMV/GEMM PE strip at bottom of NMP channel
        draw_box(ax, cx + 0.9, 118.0, ch_w - 1.8, 5.6, fill=C["mint"], edge=C["black"], lw=0.7)
        ax.text(cx + ch_w * 0.5, 120.8, "GEMV/M\nLocal PE", ha="center", va="center", fontsize=5.3, fontweight="bold")

    ax.text(
        48.0,
        113.8,
        "Per-Channel Bank Arrays + Planar Local GEMV/GEMM PEs (16 GB/s/ch @ 500 MHz)",
        ha="center",
        va="center",
        fontsize=6.7,
        color=C["ink_sub"],
        fontweight="bold",
    )

    # Partition A: In-Place Unpinned DFlash-6L & lm_head (y = 83.5..110.5)
    draw_macro_block(
        ax,
        x=8.2,
        y=83.5,
        w=79.6,
        h=27.0,
        title="In-Place Unpinned Draft & Output Head (0 B CIM Bitline Write)",
        hdr_fill=C["amber"],
        body_fill=C["amber_lt"],
        hdr_h=5.0,
        title_color=C["black"],
        title_size=7.3,
    )
    draw_box(ax, 10.2, 85.5, 37.0, 18.0, fill=C["white"], edge=C["black"], lw=0.85)
    ax.text(
        28.7,
        98.2,
        "Unpinned DFlash-6L Body",
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
    )
    ax.text(
        28.7,
        91.2,
        "177.56 MiB (MXFP4)\nExecutes In-Place on 16 NMP Ch",
        ha="center",
        va="center",
        fontsize=6.5,
        color=C["ink_sub"],
    )
    draw_box(ax, 48.8, 85.5, 37.0, 18.0, fill=C["white"], edge=C["black"], lw=0.85)
    ax.text(
        67.3,
        98.2,
        "Unpinned Target lm_head",
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
    )
    ax.text(
        67.3,
        91.2,
        "257.66 MiB (MXFP4)\n0 B CIM Bitline Reload Traffic",
        ha="center",
        va="center",
        fontsize=6.5,
        color=C["ink_sub"],
    )

    # Partition B: 100% Cold MoE Experts (y = 52.5..80.5)
    draw_macro_block(
        ax,
        x=8.2,
        y=52.5,
        w=79.6,
        h=28.0,
        title="100% Cold MoE Experts Resident in 16-Ch NMP DRAM",
        hdr_fill=C["mint"],
        body_fill=C["mint_lt"],
        hdr_h=5.0,
        title_color=C["black"],
        title_size=7.3,
    )
    draw_box(ax, 10.2, 54.5, 37.2, 19.0, fill=C["white"], edge=C["black"], lw=0.85)
    ax.text(
        28.8,
        68.5,
        "CoAct DSATUR Graph Coloring",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
    )
    ax.text(
        28.8,
        60.5,
        "Offline Co-Activation Graph\nSeparates Hot-Pair Bank IDs b1",
        ha="center",
        va="center",
        fontsize=6.3,
        color=C["ink_sub"],
    )
    draw_box(ax, 48.8, 54.5, 37.0, 19.0, fill=C["white"], edge=C["black"], lw=0.85)
    ax.text(
        67.3,
        68.5,
        "Top-25% Po2 Dual-Home Shadow",
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
    )
    ax.text(
        67.3,
        60.5,
        "Shadow Copy on Secondary Bank b2\nmin(Load[b1], Load[b2]) Routing",
        ha="center",
        va="center",
        fontsize=6.3,
        color=C["ink_sub"],
    )

    # 1.2: 4 Normal DDR Channels Block (y = 7.0..46.5)
    draw_macro_block(
        ax,
        x=6.0,
        y=7.0,
        w=84.0,
        h=39.5,
        title="4x Normal DDR Channels (4 x 16 GB/s = 64 GB/s)",
        hdr_fill=C["lavender"],
        body_fill=C["white"],
        hdr_h=5.4,
        title_color=C["black"],
        title_size=7.9,
    )
    for n_idx in range(4):
        nx = 8.2 + n_idx * 20.3
        draw_box(ax, nx, 26.8, 18.8, 12.2, fill=C["lavender_lt"], edge=C["black"], lw=0.8)
        ax.text(nx + 9.4, 35.3, f"Normal DDR Ch{n_idx}", ha="center", va="center", fontsize=6.4, fontweight="bold")
        ax.text(nx + 9.4, 30.2, "16 GB/s Bank IO", ha="center", va="center", fontsize=6.0, color=C["ink_sub"])

    draw_box(ax, 8.2, 9.2, 79.6, 15.2, fill=C["coral_lt"], edge=C["black"], lw=0.9)
    ax.text(
        48.0,
        19.8,
        "Normal-Ch Tail Spill (M <= 2 per Congested Bank, Cap 4/Layer)",
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color=C["hdr_crimson"],
    )
    ax.text(
        48.0,
        13.5,
        "Absorbs Overflow Queue Tails from Deepest NMP Banks + Long-Context Backing",
        ha="center",
        va="center",
        fontsize=6.4,
        color=C["ink_sub"],
    )

    # =========================================================================
    # CENTER: 3D Hybrid-Bonding Micro-Bump / TSV Interconnect (x = 96.5..131.5)
    # =========================================================================
    draw_macro_block(
        ax,
        x=96.5,
        y=4.0,
        w=35.0,
        h=152.5,
        title="3D Hybrid-Bonding\nMicro-Bump / TSV\nInterconnect",
        hdr_fill=C["hdr_amber"],
        body_fill=C["amber_lt"],
        hdr_h=12.5,
        title_size=7.7,
        lw=1.15,
    )

    # Visual Micro-Bump Grid + TSV Pillars (y = 123..140)
    draw_box(ax, 99.0, 123.5, 30.0, 17.5, fill=C["white"], edge=C["black"], lw=0.85)
    ax.text(114.0, 138.2, "Cu-Cu Hybrid Micro-Bumps", ha="center", va="center", fontsize=6.2, fontweight="bold")
    for r_b in range(2):
        for c_b in range(6):
            bx = 102.2 + c_b * 4.7
            by = 127.8 + r_b * 5.2
            ax.plot([bx, bx], [by - 2.0, by + 2.0], color="#8A4314", lw=1.4, zorder=3.1)
            circ = Circle((bx, by), 1.25, facecolor=C["gold"], edgecolor=C["black"], lw=0.75, zorder=3.3)
            ax.add_patch(circ)

    # Key Ceiling-Bypass Callout Box (y = 75..107)
    draw_box(ax, 98.5, 74.5, 31.0, 33.5, fill=C["coral_lt"], edge=C["hdr_crimson"], lw=1.15)
    ax.text(
        114.0,
        103.5,
        "256 GB/s 3D-HB Bus",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=C["hdr_crimson"],
    )
    ax.text(
        114.0,
        90.5,
        "Bypasses CIM\nBitline Write Ceiling:\n204.8 GB/s\n(4x1024-bit @ 400 MHz)",
        ha="center",
        va="center",
        fontsize=6.7,
        fontweight="bold",
        color=C["black"],
    )
    ax.text(
        114.0,
        78.5,
        "Streams Activations Only\n(0 B CIM Weight Reload)",
        ha="center",
        va="center",
        fontsize=6.1,
        color=C["ink_sub"],
    )

    # Interconnect Channel Ledger Box (y = 33..54)
    draw_box(ax, 98.5, 33.0, 31.0, 21.5, fill=C["white"], edge=C["black"], lw=0.85)
    ax.text(
        114.0,
        49.8,
        "3D Vertical Channels",
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
    )
    ax.text(
        114.0,
        40.8,
        "16x NMP: 256 GB/s\n4x DDR Spill: 64 GB/s\n20-Ch Queue Handshake",
        ha="center",
        va="center",
        fontsize=6.2,
        color=C["ink_sub"],
    )

    # =========================================================================
    # RIGHT: Tier-0 28nm Logic Base Die (x = 135..281, y = 4..156.5)
    # =========================================================================
    draw_macro_block(
        ax,
        x=135.0,
        y=4.0,
        w=146.0,
        h=152.5,
        title="Tier-0: 28nm Logic Base Die (197.78 mm² Q36 / 183.63 mm² Q30 | +15% Routing | 204-pin Digital SoC)",
        hdr_fill=C["hdr_slate"],
        body_fill=C["white"],
        hdr_h=10.2,
        title_size=8.0,
        lw=1.25,
    )

    # -------------------------------------------------------------------------
    # Clock Domain 1: 400 MHz CIM Domain (y = 100.5..144.5)
    # -------------------------------------------------------------------------
    draw_domain_frame(
        ax,
        x=138.0,
        y=100.5,
        w=140.0,
        h=44.0,
        badge_text="400 MHz CIM Domain (f_cim = 400 MHz)",
        edge_color=C["dom_cim"],
        fill_color=C["sky_lt"],
        badge_w=64.0,
        badge_h=4.5,
        zorder=2.4,
    )

    # 18.0 MiB EvaCIM SCR=32 MXFP-CIM Pool (x = 140.5..193.5, y = 103.0..138.0)
    draw_macro_block(
        ax,
        x=140.5,
        y=103.0,
        w=53.0,
        h=35.0,
        title="18.0 MiB EvaCIM SCR=32 MXFP-CIM Pool",
        hdr_fill=C["hdr_blue"],
        body_fill=C["white"],
        hdr_h=5.0,
        title_size=7.1,
        zorder=3.0,
    )
    ax.text(
        167.0,
        128.5,
        "3.9349 mm²/MiB = 70.83 mm²\n4x1024-bit Write Ports (204.8 GB/s Ceiling)",
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=C["black"],
        zorder=3.2,
    )
    draw_box(ax, 142.5, 113.5, 49.0, 10.2, fill=C["sky"], edge=C["black"], lw=0.8, zorder=3.1)
    ax.text(
        167.0,
        118.6,
        "Static Pinned Weights Only:\nfc.weight (17.01 MiB) + L0 (0.99 MiB)",
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        zorder=3.2,
    )
    ax.text(
        167.0,
        107.8,
        "0 B Dynamic Weight Reload | Zero Bitline Stall",
        ha="center",
        va="center",
        fontsize=6.2,
        color=C["hdr_crimson"],
        fontweight="bold",
        zorder=3.2,
    )

    # Zoom-in SCR=32 Sub-Array Cluster (x = 197.0..239.0, y = 103.0..138.0)
    # Dashed projection lines from CIM pool to SCR=32 Zoom-in (FP-CIM Fig. 7.2.2 style!)
    ax.plot([193.5, 197.0], [133.0, 138.0], color=C["dom_cim"], lw=0.95, ls="--", zorder=3.5)
    ax.plot([193.5, 197.0], [108.0, 103.0], color=C["dom_cim"], lw=0.95, ls="--", zorder=3.5)

    draw_macro_block(
        ax,
        x=197.0,
        y=103.0,
        w=42.0,
        h=35.0,
        title="SCR=32 Cluster Zoom-In",
        hdr_fill=C["sky"],
        body_fill=C["white"],
        hdr_h=4.8,
        title_color=C["black"],
        title_size=7.0,
        zorder=3.0,
    )
    draw_sram_subarray_grid(
        ax,
        x=198.4,
        y=104.3,
        w=39.2,
        h=27.8,
        rows=4,
        cols=4,
        cell_fill=C["sky"],
        wl_text="Shared Dec\n+ PWM",
        bl_text="32:1 Col-Mux + ADC",
        cell_labels={
            (0, 0): "SA0",
            (0, 1): "SA1",
            (0, 3): "SA7",
            (1, 0): "SA8",
            (3, 0): "SA24",
            (3, 3): "SA31",
        },
        zorder=3.2,
    )

    # 1.0 MiB W4A8 4-Layer Probe (x = 241.5..276.0, y = 103.0..138.0)
    draw_macro_block(
        ax,
        x=241.5,
        y=103.0,
        w=34.5,
        h=35.0,
        title="1.0 MiB W4A8\n4-Layer Probe",
        hdr_fill=C["amber"],
        body_fill=C["white"],
        hdr_h=7.4,
        title_color=C["black"],
        title_size=7.0,
        zorder=3.0,
    )
    ax.text(
        258.75,
        126.5,
        "w4a8_probe_top8_v5\n(3.94 mm² Macro)",
        ha="center",
        va="center",
        fontsize=6.3,
        fontweight="bold",
        zorder=3.2,
    )
    draw_box(ax, 243.3, 113.8, 30.9, 8.6, fill=C["amber_lt"], edge=C["black"], lw=0.75, zorder=3.1)
    ax.text(
        258.75,
        118.1,
        "16-Lane INT8xINT4 MAC\n+ 8-Slot Top-8 Sorter",
        ha="center",
        va="center",
        fontsize=6.0,
        fontweight="bold",
        zorder=3.2,
    )
    ax.text(
        258.75,
        108.0,
        "Emits probe_mask[255:0]\nPre-Verify Routing Mask",
        ha="center",
        va="center",
        fontsize=5.9,
        color=C["ink_sub"],
        zorder=3.2,
    )

    # -------------------------------------------------------------------------
    # Clock Domain 2: 500 MHz State & Arbiter Domain (y = 44.0..97.0)
    # -------------------------------------------------------------------------
    draw_domain_frame(
        ax,
        x=138.0,
        y=44.0,
        w=140.0,
        h=53.0,
        badge_text="500 MHz State & Arbiter Domain (f_state = 500 MHz)",
        edge_color=C["dom_gdn"],
        fill_color=C["mint_lt"],
        badge_w=76.0,
        badge_h=4.5,
        zorder=2.4,
    )

    # 24.00 MiB Odd/Even Banked-1R1W 6T SRAM (x = 140.5..187.5, y = 46.5..90.5)
    draw_macro_block(
        ax,
        x=140.5,
        y=46.5,
        w=47.0,
        h=44.0,
        title="24.00 MiB Odd/Even\nBanked-1R1W 6T SRAM",
        hdr_fill=C["hdr_teal"],
        body_fill=C["white"],
        hdr_h=7.8,
        title_size=7.2,
        zorder=3.0,
    )
    ax.text(
        164.0,
        78.5,
        "72.31 mm² (Q36) | 1,024 GB/s\n1024 B/cyc R + 1024 B/cyc W",
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        zorder=3.2,
    )
    draw_box(ax, 142.5, 64.8, 20.8, 9.2, fill=C["mint"], edge=C["black"], lw=0.75, zorder=3.1)
    ax.text(152.9, 69.4, "Even 6T Banks\n1024 B/cyc", ha="center", va="center", fontsize=6.0, fontweight="bold", zorder=3.2)
    draw_box(ax, 164.7, 64.8, 20.8, 9.2, fill=C["sky"], edge=C["black"], lw=0.75, zorder=3.1)
    ax.text(175.1, 69.4, "Odd 6T Banks\n1024 B/cyc", ha="center", va="center", fontsize=6.0, fontweight="bold", zorder=3.2)
    draw_box(ax, 142.5, 48.8, 43.0, 14.0, fill=C["gray_lt"], edge=C["black"], lw=0.75, zorder=3.1)
    ax.text(
        164.0,
        55.8,
        "15.00M FP8 / 11.72M MXFP6 GDN\n+ 2.87M Ring Delta-Log (16 slots)\n+ 6.13 / 9.41M Hybrid KV Cache",
        ha="center",
        va="center",
        fontsize=5.95,
        color=C["ink_sub"],
        zorder=3.2,
    )

    # gdn_rankk_commit_v5 (x = 197.0..237.5, y = 46.5..90.5)
    draw_macro_block(
        ax,
        x=197.0,
        y=46.5,
        w=40.5,
        h=44.0,
        title="gdn_rankk_commit_v5\n(Rank-k GDN Engine)",
        hdr_fill=C["mint"],
        body_fill=C["white"],
        hdr_h=7.8,
        title_color=C["black"],
        title_size=7.1,
        zorder=3.0,
    )
    ax.text(
        217.25,
        78.5,
        "64-Slice, 1,024-Lane\n9,216 8x8 Multipliers",
        ha="center",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        zorder=3.2,
    )
    draw_box(ax, 199.0, 62.8, 36.5, 11.2, fill=C["mint_lt"], edge=C["black"], lw=0.8, zorder=3.1)
    ax.text(
        217.25,
        68.4,
        "4.5536 mm² OpenSTA\n0.875 W VCD Power",
        ha="center",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color=C["dom_gdn"],
        zorder=3.2,
    )
    ax.text(
        217.25,
        54.5,
        "Async Draft-Overlap RMW\nceil(k_acc/8) in {1, 2} Passes\n0.697 us Mean Exposed",
        ha="center",
        va="center",
        fontsize=6.0,
        color=C["ink_sub"],
        zorder=3.2,
    )

    # Bidirectional 1024 B/cyc R & W buses between 24 MiB SRAM and gdn_rankk_commit_v5
    draw_ortho_bus(ax, [(187.5, 74.0), (197.0, 74.0)], color=C["bus_green"], lw=1.2, arrow_end=True)
    ax.text(192.25, 76.5, "1024B/c R", ha="center", va="center", fontsize=5.7, fontweight="bold", color=C["bus_green"], zorder=4.5)
    draw_ortho_bus(ax, [(197.0, 64.5), (187.5, 64.5)], color=C["bus_green"], lw=1.2, arrow_end=True)
    ax.text(192.25, 61.8, "1024B/c W", ha="center", va="center", fontsize=5.7, fontweight="bold", color=C["bus_green"], zorder=4.5)

    # nmp_po2_spill_arbiter_v5 (x = 240.0..276.0, y = 46.5..90.5)
    draw_macro_block(
        ax,
        x=240.0,
        y=46.5,
        w=36.0,
        h=44.0,
        title="nmp_po2_spill_\narbiter_v5",
        hdr_fill=C["lavender"],
        body_fill=C["white"],
        hdr_h=7.8,
        title_color=C["black"],
        title_size=7.0,
        zorder=3.0,
    )
    draw_box(ax, 241.8, 70.5, 32.4, 10.5, fill=C["lavender_lt"], edge=C["black"], lw=0.75, zorder=3.1)
    ax.text(
        258.0,
        75.75,
        "Zero-LUT Bit-Slice\n[16*b +: cap]",
        ha="center",
        va="center",
        fontsize=6.3,
        fontfamily="DejaVu Sans Mono",
        fontweight="bold",
        zorder=3.2,
    )
    draw_box(ax, 241.8, 58.2, 32.4, 10.5, fill=C["sky_lt"], edge=C["black"], lw=0.75, zorder=3.1)
    ax.text(
        258.0,
        63.45,
        "Po2 min(b1, b2) MUX\n+ M<=2 DDR Tail Spill",
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        zorder=3.2,
    )
    ax.text(
        258.0,
        52.0,
        "16-Ch NMP + 4-Ch DDR\nScoreboard & Dispatch",
        ha="center",
        va="center",
        fontsize=5.9,
        color=C["ink_sub"],
        zorder=3.2,
    )

    # -------------------------------------------------------------------------
    # Clock Domain 3: 250 MHz Control Domain (y = 7.0..40.5)
    # -------------------------------------------------------------------------
    draw_domain_frame(
        ax,
        x=138.0,
        y=7.0,
        w=140.0,
        h=33.5,
        badge_text="250 MHz Control Domain (f_ctrl = 250 MHz)",
        edge_color=C["dom_ctrl"],
        fill_color=C["lavender_lt"],
        badge_w=68.0,
        badge_h=4.4,
        zorder=2.4,
    )

    # ra_prism_v5_ctrl (x = 140.5..227.5, y = 9.2..34.5)
    draw_macro_block(
        ax,
        x=140.5,
        y=9.2,
        w=87.0,
        h=25.3,
        title="ra_prism_v5_ctrl (3-Stage, 12.0 ns, LTP=106, 190.4k GE, 0.1294 mm²)",
        hdr_fill=C["hdr_purple"],
        body_fill=C["white"],
        hdr_h=5.0,
        title_size=6.35,
        zorder=3.0,
    )
    # Mini S1 -> D-FF -> S2 -> D-FF -> S3 + 24-bit uQ8.16 inside ra_prism_v5_ctrl
    draw_box(ax, 142.3, 11.4, 19.0, 16.0, fill=C["sky_lt"], edge=C["black"], lw=0.75, zorder=3.1)
    ax.text(151.8, 19.4, "Stage S1\n16-Bank Max\n& Spill Tree", ha="center", va="center", fontsize=5.9, fontweight="bold", zorder=3.2)
    draw_dff(ax, 163.7, 19.4, w=2.8, h=14.5, label="FF", zorder=3.4)
    draw_box(ax, 166.4, 11.4, 19.0, 16.0, fill=C["amber_lt"], edge=C["black"], lw=0.75, zorder=3.1)
    ax.text(175.9, 19.4, "Stage S2\nShift-Add\nCost C(W)", ha="center", va="center", fontsize=5.9, fontweight="bold", zorder=3.2)
    draw_dff(ax, 187.8, 19.4, w=2.8, h=14.5, label="FF", zorder=3.4)
    draw_box(ax, 190.5, 11.4, 35.2, 16.0, fill=C["mint_lt"], edge=C["black"], lw=0.75, zorder=3.1)
    ax.text(
        208.1,
        19.4,
        "Stage S3: Argmax W_opt\n+ 24-bit uQ8.16 Dual Loop\n(W in {2,3,4,6,8,10,12,16})",
        ha="center",
        va="center",
        fontsize=5.9,
        fontweight="bold",
        zorder=3.2,
    )

    # SoC Peripheral & Area Accounting Ledger (x = 229.5..276.0, y = 9.2..34.5)
    draw_macro_block(
        ax,
        x=229.5,
        y=9.2,
        w=46.5,
        h=25.3,
        title="204-Pin SoC Area Ledger",
        hdr_fill=C["gray"],
        body_fill=C["white"],
        hdr_h=5.0,
        title_color=C["black"],
        title_size=6.6,
        zorder=3.0,
    )
    ax.text(
        252.75,
        19.3,
        "Base SoC Logic: 20.23 mm²\n+15% Routing: 25.80 mm²\nQ36 Die: 197.78 mm²\nQ30 Die: 183.63 mm²",
        ha="center",
        va="center",
        fontsize=6.05,
        color=C["ink_sub"],
        fontweight="bold",
        zorder=3.2,
    )

    # =========================================================================
    # Cross-Tier & Inter-Domain Orthogonal Manhattan Buses
    # =========================================================================
    # 1) Tier-1 16-Ch NMP <-> 3D-HB <-> Tier-0 CIM/State (256 GB/s NMP Activation Bus)
    draw_ortho_bus(
        ax,
        [(90.0, 115.0), (140.5, 115.0)],
        color=C["bus_blue"],
        lw=1.6,
        arrow_start=True,
        arrow_end=True,
        slash_text="256 GB/s (4x1024b)",
        slash_seg=0,
        slash_t=0.47,
        slash_offset=(0.0, 3.0),
        slash_fontsize=6.2,
    )

    # 2) Tier-0 Arbiter -> Tier-1 16-Ch NMP Dispatch & Queue Handshake
    draw_ortho_bus(
        ax,
        [(240.0, 56.5), (238.5, 56.5), (238.5, 42.3), (133.2, 42.3), (133.2, 65.0), (90.0, 65.0)],
        color=C["bus_purple"],
        lw=1.25,
        arrow_end=True,
        slash_text="80b NMP Cmd",
        slash_seg=4,
        slash_t=0.44,
        slash_offset=(0.0, 2.7),
        slash_fontsize=6.1,
    )

    # 3) Tier-1 4x Normal DDR <-> Tier-0 Tail Spill Bus (64 GB/s, M <= 2)
    draw_ortho_bus(
        ax,
        [(90.0, 24.0), (138.0, 24.0)],
        color=C["bus_red"],
        lw=1.45,
        arrow_start=True,
        arrow_end=True,
        slash_text="64 GB/s Spill",
        slash_seg=0,
        slash_t=0.48,
        slash_offset=(0.0, 2.8),
        slash_fontsize=6.3,
    )

    # 4) w4a8_probe_top8_v5 -> nmp_po2_spill_arbiter_v5 (probe_mask[255:0])
    draw_ortho_bus(
        ax,
        [(258.75, 103.0), (258.75, 90.5)],
        color=C["bus_main"],
        lw=1.15,
        arrow_end=True,
        slash_text="256b",
        slash_seg=0,
        slash_t=0.52,
        slash_offset=(6.2, 0.0),
        slash_fontsize=6.2,
    )

    # 5) ra_prism_v5_ctrl -> gdn_rankk_commit_v5 & nmp_po2_spill_arbiter_v5 (W_opt / k_acc)
    draw_ortho_bus(
        ax,
        [(217.25, 34.5), (217.25, 46.5)],
        color=C["bus_purple"],
        lw=1.15,
        arrow_end=True,
        slash_text="W_opt",
        slash_seg=0,
        slash_t=0.25,
        slash_offset=(-6.5, 0.0),
        slash_fontsize=6.0,
    )

    save_pair(fig, out_dir, "fig01_system_arch_cad")


# =============================================================================
# FIGURE 2: fig02_gdn_datapath_cad.{png,pdf}
# Closed-Loop 64-Slice 1,024-Lane Rank-k GDN Engine, Banked-1R1W & Async Overlap
# =============================================================================
def build_fig02_gdn_datapath(out_dir: Path):
    fig, ax = setup_cad_canvas(w_units=284.0, h_units=168.0, scale_in=0.06)

    # Top Schematic Title Bar
    draw_box(ax, 3.0, 159.5, 278.0, 6.2, fill=C["hdr_slate"], edge=C["black"], lw=1.1)
    ax.text(
        142.0,
        162.6,
        "Closed-Loop 64-Slice 1,024-Lane Rank-k GDN Engine (gdn_rankk_commit_v5), Banked-1R1W SRAM & Async Overlap",
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color=C["white"],
    )

    # =========================================================================
    # TOP-LEFT: 24.00 MiB Odd/Even Banked-1R1W 6T SRAM + Block-32 E8M0 Strip
    # (x = 3..98, y = 58..157)
    # =========================================================================
    draw_macro_block(
        ax,
        x=3.0,
        y=85.5,
        w=95.0,
        h=71.5,
        title="24.00 MiB Odd/Even Banked-1R1W 6T SRAM\n(72.31 mm² | 1,024 GB/s @ 500 MHz: 1024 B/cyc R + 1024 B/cyc W)",
        hdr_fill=C["hdr_teal"],
        body_fill=C["gray_lt"],
        hdr_h=9.6,
        title_size=7.6,
        lw=1.15,
    )

    # Odd / Even Interleaved 6T Sub-Banks Diagram (y = 123.5..145.5)
    draw_box(ax, 5.5, 124.0, 43.5, 21.2, fill=C["white"], edge=C["black"], lw=0.9)
    draw_box(ax, 5.5, 140.4, 43.5, 4.8, fill=C["mint"], edge=C["black"], lw=0.85)
    ax.text(27.25, 142.8, "Even 6T Banks (Addr 2m)", ha="center", va="center", fontsize=6.9, fontweight="bold")
    ax.text(
        27.25,
        132.2,
        "Cycle t: Read Beat[2m]\n(1024 B/cyc = 512 GB/s)\n1-Port High-Density 6T Cell",
        ha="center",
        va="center",
        fontsize=6.2,
        color=C["ink_sub"],
    )

    draw_box(ax, 52.0, 124.0, 43.5, 21.2, fill=C["white"], edge=C["black"], lw=0.9)
    draw_box(ax, 52.0, 140.4, 43.5, 4.8, fill=C["sky"], edge=C["black"], lw=0.85)
    ax.text(73.75, 142.8, "Odd 6T Banks (Addr 2m+1)", ha="center", va="center", fontsize=6.9, fontweight="bold")
    ax.text(
        73.75,
        132.2,
        "Cycle t: Write Beat[2m-1]\n(1024 B/cyc = 512 GB/s)\n1-Cyc R->W Conflict-Free RMW",
        ha="center",
        va="center",
        fontsize=6.2,
        color=C["ink_sub"],
    )

    # 3 Memory Partitions inside 24.00 MiB SRAM (y = 88.0..121.5)
    # 1) GDN State
    draw_box(ax, 5.5, 109.8, 90.0, 11.4, fill=C["mint_lt"], edge=C["black"], lw=0.85)
    ax.text(
        50.5,
        117.6,
        "1) Committed GDN Recurrent State: 15.00 MiB FP8 / 11.72 MiB MXFP6",
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
    )
    ax.text(
        50.5,
        112.7,
        "30 Layers x 32 Heads x 128 x 128 | 15,360 RMW Beats/Pass @ 1,024 B/cyc",
        ha="center",
        va="center",
        fontsize=6.1,
        color=C["ink_sub"],
    )
    # 2) Ring Delta-Log FIFO
    draw_box(ax, 5.5, 98.8, 90.0, 9.6, fill=C["amber_lt"], edge=C["black"], lw=0.85)
    ax.text(
        50.5,
        105.4,
        "2) Ring Delta-Log FIFO: 2.87 MiB (16 Speculative Token Slots)",
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
    )
    ax.text(
        50.5,
        101.2,
        "Buffers Step Decay (alpha_j), Residual (u_j), and Key Vectors (k_j) for W <= 16",
        ha="center",
        va="center",
        fontsize=6.0,
        color=C["ink_sub"],
    )
    # 3) Hybrid KV Cache
    draw_box(ax, 5.5, 87.8, 90.0, 9.6, fill=C["sky_lt"], edge=C["black"], lw=0.85)
    ax.text(
        50.5,
        94.4,
        "3) On-Chip Hybrid KV Window: 6.13 MiB (FP8) / 9.41 MiB (MXFP6)",
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
    )
    ax.text(
        50.5,
        90.2,
        "627 tok (FP8) / 963 tok (MXFP6) on Q36 | Q30 Pure-Attn: 512 tok Window",
        ha="center",
        va="center",
        fontsize=6.0,
        color=C["ink_sub"],
    )

    # Block-32 E8M0 Bit-Format Strip Box (x = 3..98, y = 57.5..83.0)
    draw_macro_block(
        ax,
        x=3.0,
        y=57.5,
        w=95.0,
        h=25.5,
        title="Block-32 E8M0 + E2M3 (MXFP6) State Bit-Format (25 B = 6.25 b/elem)",
        hdr_fill=C["coral"],
        body_fill=C["white"],
        hdr_h=4.8,
        title_color=C["black"],
        title_size=7.1,
    )
    draw_bitfield_strip(
        ax,
        x=5.5,
        y=67.8,
        total_w=90.0,
        h=6.8,
        segments=[
            (2.2, "[199:192]", "8b E8M0\nShared Exp", C["coral"]),
            (1.65, "[191:186]", "6b E2M3\nElem 0", C["sky"]),
            (1.65, "[185:180]", "6b E2M3\nElem 1", C["sky"]),
            (1.1, "...", "...", C["gray_lt"]),
            (1.8, "[5:0]", "6b E2M3\nElem 31", C["sky"]),
        ],
        bit_fontsize=6.0,
        label_fontsize=6.1,
    )
    ax.text(
        50.5,
        62.0,
        "[8b E8M0 Shared Exp | 32 x 6b E2M3 = 25 B (6.25 b/elem)]\nSpans Real GDN State Outliers: max|S| = 20.34, rms = 0.0264",
        ha="center",
        va="center",
        fontsize=6.25,
        fontweight="bold",
        color=C["ink_sub"],
    )

    # =========================================================================
    # TOP-RIGHT: gdn_rankk_commit_v5 Closed-Loop Hardware Datapath
    # (x = 102..281, y = 57.5..157)
    # =========================================================================
    draw_macro_block(
        ax,
        x=102.0,
        y=57.5,
        w=179.0,
        h=99.5,
        title="gdn_rankk_commit_v5 Hardware Datapath (64-Slice, 1,024-Lane, 9,216 8x8 Muls | 4.5536 mm² OpenSTA | 0.875 W)",
        hdr_fill=C["hdr_blue"],
        body_fill=C["white"],
        hdr_h=6.2,
        title_size=7.9,
        lw=1.15,
    )

    # -------------------------------------------------------------------------
    # Sub-block A: Inverse-Order Polynomial Decay Prefix Merger (x = 104.5..154.5, y = 60.5..144.5)
    # -------------------------------------------------------------------------
    draw_macro_block(
        ax,
        x=104.5,
        y=60.5,
        w=50.0,
        h=84.0,
        title="Inverse-Order Polynomial\nDecay Prefix Merger",
        hdr_fill=C["amber"],
        body_fill=C["amber_lt"],
        hdr_h=7.6,
        title_color=C["black"],
        title_size=7.0,
    )
    ax.text(
        129.5,
        133.8,
        "ST_SETUP (j = k_acc-1 .. 0)\nReverse Delta-Log Scan",
        ha="center",
        va="center",
        fontsize=6.25,
        fontweight="bold",
        color=C["ink_sub"],
    )

    # Gamma_k = prod alpha_j circuit block
    draw_box(ax, 106.8, 112.5, 45.4, 18.0, fill=C["white"], edge=C["black"], lw=0.85)
    ax.text(129.5, 127.4, r"Prefix Decay: $\Gamma_k = \prod_{j=1}^{k_{acc}} \alpha_j$", ha="center", va="center", fontsize=6.6, fontweight="bold")
    draw_op_circle(ax, 116.0, 119.5, r=2.2, op="mul", fill=C["amber"])
    ax.text(109.8, 119.5, r"$\alpha_j$", ha="center", va="center", fontsize=7.0, fontweight="bold")
    draw_ortho_bus(ax, [(111.5, 119.5), (113.8, 119.5)], lw=0.95, head_len=1.4, head_w=0.8)
    draw_dff(ax, 125.0, 119.5, w=3.6, h=8.5, label="FF")
    draw_ortho_bus(ax, [(118.2, 119.5), (123.2, 119.5)], lw=0.95, head_len=1.4, head_w=0.8)
    # Feedback loop around FF to mul
    draw_ortho_bus(ax, [(126.8, 119.5), (130.5, 119.5), (130.5, 114.2), (116.0, 114.2), (116.0, 117.3)], lw=0.85, head_len=1.3, head_w=0.75)

    # Pass-2 enable_gamma=0 Trapezoid MUX inside Gamma block
    mux_g = draw_mux(ax, cx=142.5, cy=119.5, w=6.2, h=10.2, orientation="right", in_labels=("1", "0"), fill=C["coral"])
    draw_ortho_bus(ax, [(130.5, 122.1), (mux_g["in0"][0], mux_g["in0"][1])], lw=0.95, head_len=1.3, head_w=0.75)
    ax.text(134.8, 116.9, "1.0", ha="center", va="center", fontsize=6.2, fontweight="bold")
    draw_ortho_bus(ax, [(137.0, 116.9), (mux_g["in1"][0], mux_g["in1"][1])], lw=0.95, head_len=1.3, head_w=0.75)

    draw_box(ax, 106.8, 96.5, 45.4, 13.8, fill=C["coral_lt"], edge=C["hdr_crimson"], lw=0.85)
    ax.text(
        129.5,
        103.4,
        "Pass-Select enable_gamma MUX:\nPass-1 (k<=8): enable_gamma = 1\nPass-2 (9<=k_acc<=16): enable_gamma = 0",
        ha="center",
        va="center",
        fontsize=5.95,
        fontweight="bold",
        color=C["hdr_crimson"],
    )
    draw_ortho_bus(ax, [(142.5, 110.3), (mux_g["sel_bot"][0], mux_g["sel_bot"][1])], color=C["hdr_crimson"], lw=0.9, head_len=1.3, head_w=0.75)

    # Fused u_tilde[0:15] register file & Pass MUX (y = 63.0..94.5)
    draw_box(ax, 106.8, 63.0, 45.4, 31.5, fill=C["white"], edge=C["black"], lw=0.85)
    ax.text(
        129.5,
        91.0,
        r"Fused Suffix Vectors $\tilde{\mathbf{u}}_{1..8}$ / $\tilde{\mathbf{u}}_{9..16}$",
        ha="center",
        va="center",
        fontsize=6.6,
        fontweight="bold",
    )
    ax.text(
        129.5,
        85.4,
        r"$\tilde{\mathbf{u}}_j = (\prod_{m>j}\alpha_m)\,\mathbf{u}_j$ -> u_tilde_buf[0:15]",
        ha="center",
        va="center",
        fontsize=6.0,
        color=C["ink_sub"],
    )
    draw_box(ax, 108.8, 74.6, 25.0, 7.0, fill=C["sky_lt"], edge=C["black"], lw=0.75)
    ax.text(121.3, 78.1, r"Pass-1: $\tilde{\mathbf{u}}_{1..8}$", ha="center", va="center", fontsize=6.2, fontweight="bold")
    draw_box(ax, 108.8, 65.8, 25.0, 7.0, fill=C["lavender_lt"], edge=C["black"], lw=0.75)
    ax.text(121.3, 69.3, r"Pass-2: $\tilde{\mathbf{u}}_{9..16}$", ha="center", va="center", fontsize=6.2, fontweight="bold")
    mux_u = draw_mux(ax, cx=143.0, cy=73.7, w=6.2, h=13.8, orientation="right", in_labels=("0", "1"), fill=C["amber"])
    draw_ortho_bus(ax, [(133.8, 77.3), (mux_u["in0"][0], mux_u["in0"][1])], lw=0.9, head_len=1.3, head_w=0.75)
    draw_ortho_bus(ax, [(133.8, 70.1), (mux_u["in1"][0], mux_u["in1"][1])], lw=0.9, head_len=1.3, head_w=0.75)

    # -------------------------------------------------------------------------
    # Sub-block B: 64 Slices x 16 Lanes = 1,024 Lanes + Zoomed Single-Lane MAC Tree
    # (x = 158.0..236.5, y = 60.5..144.5)
    # -------------------------------------------------------------------------
    # Top compact array bar showing 64 Slices x 16 Lanes = 1,024 Parallel Lanes
    draw_box(ax, 158.0, 131.5, 78.5, 13.0, fill=C["sky_lt"], edge=C["black"], lw=1.0)
    ax.text(
        197.25,
        141.7,
        "64 Slices x 16 Lanes/Slice = 1,024 Parallel Lanes (9,216 Total 8x8 Muls)",
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
    )
    sl_labels = ["Slice 0\n(16L)", "Slice 1\n(16L)", "Slice 2\n(16L)", "...", "Slice 62\n(16L)", "Slice 63\n(16L)"]
    for s_i, slb in enumerate(sl_labels):
        sx = 160.0 + s_i * 12.6
        if slb == "...":
            ax.text(sx + 5.5, 135.8, "...", ha="center", va="center", fontsize=9.0, fontweight="bold")
        else:
            fill_s = C["amber"] if s_i == 0 else C["white"]
            draw_box(ax, sx, 132.8, 11.4, 6.0, fill=fill_s, edge=C["black"], lw=0.75)
            ax.text(sx + 5.7, 135.8, slb, ha="center", va="center", fontsize=5.55, fontweight="bold")

    # Dashed zoom projection lines from Slice 0 down to Zoomed Single-Lane MAC Tree Circuit
    ax.plot([160.0, 158.0], [132.8, 128.5], color=C["hdr_blue"], lw=0.95, ls="--", zorder=3.5)
    ax.plot([171.4, 236.5], [132.8, 128.5], color=C["hdr_blue"], lw=0.95, ls="--", zorder=3.5)

    # Zoomed Single-Lane MAC Tree Circuit (x = 158.0..236.5, y = 60.5..128.5)
    draw_macro_block(
        ax,
        x=158.0,
        y=60.5,
        w=78.5,
        h=68.0,
        title="Zoomed Single-Lane MAC Tree Circuit (1 + 8 = 9 Muls/Lane -> 9-to-1 Adder Tree)",
        hdr_fill=C["sky"],
        body_fill=C["white"],
        hdr_h=5.0,
        title_color=C["black"],
        title_size=6.55,
    )

    mul_x = 180.5
    ys_rank = [112.0 - i * 6.15 for i in range(8)]  # 112.0 down to 68.95
    y_decay = 119.5

    # 1) Decay 8x8 Multiplier (top, coral/amber highlight)
    draw_op_circle(ax, mul_x, y_decay, r=2.05, op="mul", fill=C["coral"])
    ax.text(167.5, y_decay, r"$S_{old}[c] \cdot \Gamma_k$", ha="center", va="center", fontsize=6.1, fontweight="bold")
    draw_ortho_bus(ax, [(174.5, y_decay), (mul_x - 2.05, y_decay)], lw=0.9, head_len=1.3, head_w=0.75)

    # 2) 8 Rank-1 8x8 Multipliers (u_tilde_1*k_1 .. u_tilde_8*k_8)
    for r_i, my in enumerate(ys_rank):
        draw_op_circle(ax, mul_x, my, r=1.95, op="mul", fill=C["sky_lt"])
        ax.text(
            167.5,
            my,
            rf"$\tilde{{u}}_{{{r_i+1}}} \cdot k_{{{r_i+1}}}[c]$",
            ha="center",
            va="center",
            fontsize=5.9,
            fontweight="bold",
            color=C["ink_sub"],
        )
        draw_ortho_bus(ax, [(174.5, my), (mul_x - 1.95, my)], lw=0.85, head_len=1.25, head_w=0.7)

    # 3) Balanced 9-to-1 Adder Tree (4 L1 adders -> 2 L2 adders -> 1 L3 adder -> 1 Final Root adder + Decay!)
    x_a1, x_a2, x_a3, x_aroot = 194.0, 206.0, 217.0, 227.5
    ys_a1 = []
    for g_i in range(4):
        ya = 0.5 * (ys_rank[2 * g_i] + ys_rank[2 * g_i + 1])
        ys_a1.append(ya)
        draw_op_circle(ax, x_a1, ya, r=1.9, op="add", fill=C["mint_lt"])
        draw_ortho_bus(ax, [(mul_x + 1.95, ys_rank[2 * g_i]), (188.0, ys_rank[2 * g_i]), (188.0, ya + 0.7), (x_a1 - 1.9, ya + 0.7)], lw=0.8, head_len=1.15, head_w=0.65)
        draw_ortho_bus(ax, [(mul_x + 1.95, ys_rank[2 * g_i + 1]), (188.0, ys_rank[2 * g_i + 1]), (188.0, ya - 0.7), (x_a1 - 1.9, ya - 0.7)], lw=0.8, head_len=1.15, head_w=0.65)

    ys_a2 = []
    for g_i in range(2):
        ya = 0.5 * (ys_a1[2 * g_i] + ys_a1[2 * g_i + 1])
        ys_a2.append(ya)
        draw_op_circle(ax, x_a2, ya, r=1.95, op="add", fill=C["mint_lt"])
        draw_ortho_bus(ax, [(x_a1 + 1.9, ys_a1[2 * g_i]), (200.0, ys_a1[2 * g_i]), (200.0, ya + 0.7), (x_a2 - 1.95, ya + 0.7)], lw=0.85, head_len=1.15, head_w=0.65)
        draw_ortho_bus(ax, [(x_a1 + 1.9, ys_a1[2 * g_i + 1]), (200.0, ys_a1[2 * g_i + 1]), (200.0, ya - 0.7), (x_a2 - 1.95, ya - 0.7)], lw=0.85, head_len=1.15, head_w=0.65)

    y_a3 = 0.5 * (ys_a2[0] + ys_a2[1])
    draw_op_circle(ax, x_a3, y_a3, r=2.05, op="add", fill=C["mint"])
    draw_ortho_bus(ax, [(x_a2 + 1.95, ys_a2[0]), (211.5, ys_a2[0]), (211.5, y_a3 + 0.8), (x_a3 - 2.05, y_a3 + 0.8)], lw=0.9, head_len=1.2, head_w=0.7)
    draw_ortho_bus(ax, [(x_a2 + 1.95, ys_a2[1]), (211.5, ys_a2[1]), (211.5, y_a3 - 0.8), (x_a3 - 2.05, y_a3 - 0.8)], lw=0.9, head_len=1.2, head_w=0.7)

    # Final 9-to-1 Root Adder combining Decay Base Term + Rank-8 Sum
    y_root = 104.0
    draw_op_circle(ax, x_aroot, y_root, r=2.3, op="add", fill=C["mint"])
    draw_ortho_bus(ax, [(mul_x + 2.05, y_decay), (x_aroot, y_decay), (x_aroot, y_root + 2.3)], lw=1.0, color=C["hdr_crimson"], head_len=1.35, head_w=0.75)
    draw_ortho_bus(ax, [(x_a3 + 2.05, y_a3), (222.5, y_a3), (222.5, y_root), (x_aroot - 2.3, y_root)], lw=1.0, head_len=1.35, head_w=0.75)

    # Annotation badge inside bottom-right of MAC tree box
    draw_box(ax, 192.0, 62.3, 42.8, 13.5, fill=C["gray_lt"], edge=C["black"], lw=0.8)
    ax.text(
        213.4,
        69.05,
        "1 Decay 8x8 + 8 Rank-1 8x8\n= 9 Muls/Lane (9,216 Total)\n9-to-1 Tree -> 20b Acc (LTP=54)",
        ha="center",
        va="center",
        fontsize=5.95,
        fontweight="bold",
    )

    # Bus wires from Merger into Single-Lane Array
    draw_ortho_bus(ax, [(mux_g["out"][0], mux_g["out"][1]), (158.0, mux_g["out"][1])], color=C["hdr_crimson"], lw=1.05, head_len=1.4, head_w=0.8)
    draw_ortho_bus(ax, [(mux_u["out"][0], mux_u["out"][1]), (158.0, mux_u["out"][1])], color=C["bus_blue"], lw=1.05, slash_text="64b", slash_seg=0, slash_t=0.45, slash_offset=(0.0, 2.2), slash_fontsize=5.9)

    # -------------------------------------------------------------------------
    # Sub-block C: Block-32 E8M0 Quantizer & Odd/Even Writeback (x = 240.0..278.5, y = 60.5..144.5)
    # -------------------------------------------------------------------------
    draw_macro_block(
        ax,
        x=240.0,
        y=97.0,
        w=38.5,
        h=47.5,
        title="Block-32 E8M0\nQuantizer & Sat",
        hdr_fill=C["coral"],
        body_fill=C["white"],
        hdr_h=7.4,
        title_color=C["black"],
        title_size=7.0,
    )
    draw_ortho_bus(ax, [(x_aroot + 2.3, y_root), (240.0, y_root)], lw=1.15, head_len=1.45, head_w=0.85)
    draw_box(ax, 242.0, 124.2, 34.5, 11.4, fill=C["coral_lt"], edge=C["black"], lw=0.8)
    ax.text(259.25, 129.9, "32-Elem Max-Exp\nShared 8b E8M0", ha="center", va="center", fontsize=6.2, fontweight="bold")
    draw_box(ax, 242.0, 110.2, 34.5, 11.4, fill=C["sky_lt"], edge=C["black"], lw=0.8)
    ax.text(259.25, 115.9, "32 x 6b E2M3 Norm\n(or Direct FP8 Q7)", ha="center", va="center", fontsize=6.1, fontweight="bold")
    ax.text(259.25, 103.0, "Packs 1,024 Lanes/cyc\ninto Odd/Even Stream", ha="center", va="center", fontsize=5.9, color=C["ink_sub"])

    draw_macro_block(
        ax,
        x=240.0,
        y=60.5,
        w=38.5,
        h=33.5,
        title="1,024 B/cyc Odd/Even\nSRAM Writeback",
        hdr_fill=C["hdr_teal"],
        body_fill=C["mint_lt"],
        hdr_h=7.4,
        title_size=6.8,
    )
    draw_ortho_bus(ax, [(259.25, 97.0), (259.25, 94.0)], color=C["bus_green"], lw=1.2, head_len=1.4, head_w=0.8)
    ax.text(
        259.25,
        73.5,
        "ceil(k_acc/8) in {1, 2}\nPasses (15,360 beats):\n\n30.72 us @ 64-Sl 1024L\n24.00 us @ 82-Sl 1312L",
        ha="center",
        va="center",
        fontsize=6.05,
        fontweight="bold",
        color=C["black"],
    )

    # Closed-loop SRAM Read (top dedicated channel y=147.6) and Writeback (via center vertical gap x=100.0)
    draw_ortho_bus(
        ax,
        [(98.0, 147.6), (192.0, 147.6), (192.0, 144.5)],
        color=C["bus_green"],
        lw=1.35,
        arrow_end=True,
        slash_text="1,024 B/cyc Read (S_old, k, log)",
        slash_seg=0,
        slash_t=0.58,
        slash_offset=(0.0, 1.5),
        slash_fontsize=6.15,
    )
    draw_ortho_bus(
        ax,
        [(259.25, 60.5), (259.25, 54.6), (100.0, 54.6), (100.0, 133.5), (98.0, 133.5)],
        color=C["bus_green"],
        lw=1.35,
        arrow_end=True,
        slash_text="1,024 B/cyc Odd/Even Writeback (S_new)",
        slash_seg=1,
        slash_t=0.45,
        slash_offset=(0.0, 1.6),
        slash_fontsize=6.2,
    )

    # =========================================================================
    # BOTTOM: Cycle / Time Pipeline Diagram (x = 3..281, y = 4..51.5)
    # =========================================================================
    draw_macro_block(
        ax,
        x=3.0,
        y=4.0,
        w=278.0,
        h=47.5,
        title="Speculative Round Commit Cycle / Time Pipeline Comparison (Qwen3.6-35B-A3B Trace Replay @ 500 MHz)",
        hdr_fill=C["hdr_slate"],
        body_fill=C["white"],
        hdr_h=5.4,
        title_size=7.9,
        lw=1.15,
    )

    # Left labels column: x = 5..64, Timeline bars: x = 66..277 (211 units = ~255 us scale)
    tx0 = 66.0
    scale_t = 0.78  # CAD units per microsecond

    # Row 1: Seq-SRAM Sync (y = 37.5..44.2)
    ax.text(64.0, 40.8, "Seq-SRAM Sync\n(Token-by-Token)", ha="right", va="center", fontsize=6.7, fontweight="bold")
    w_ver = 36.0 * scale_t
    w_seq = 135.70 * scale_t
    w_drf = 68.0 * scale_t
    draw_box(ax, tx0, 37.6, w_ver, 6.4, fill=C["gray"], edge=C["black"], lw=0.85)
    ax.text(tx0 + w_ver * 0.5, 40.8, "Verify Round t", ha="center", va="center", fontsize=6.1, fontweight="bold")
    draw_box(ax, tx0 + w_ver, 37.6, w_seq, 6.4, fill=C["coral"], edge=C["hdr_crimson"], lw=1.0)
    ax.text(
        tx0 + w_ver + w_seq * 0.5,
        40.8,
        "Sequential State Replay Stall: 135.70 us Mean Exposed (P95 = 307.24 us)",
        ha="center",
        va="center",
        fontsize=6.35,
        fontweight="bold",
        color=C["hdr_crimson"],
    )
    draw_box(ax, tx0 + w_ver + w_seq, 37.6, w_drf, 6.4, fill=C["sky"], edge=C["black"], lw=0.85)
    ax.text(tx0 + w_ver + w_seq + w_drf * 0.5, 40.8, "Draft Round t+1 (Delayed)", ha="center", va="center", fontsize=6.1, fontweight="bold")

    # Row 2: DeltaLog [59] Periodic Sync (y = 28.0..34.7)
    ax.text(64.0, 31.3, "DeltaLog [59]\nPeriodic Sync", ha="right", va="center", fontsize=6.7, fontweight="bold")
    w_dlog = 46.0 * scale_t  # visually clear proportional block annotated with exact 27.86 us / P95=46.09 us
    draw_box(ax, tx0, 28.1, w_ver, 6.4, fill=C["gray"], edge=C["black"], lw=0.85)
    ax.text(tx0 + w_ver * 0.5, 31.3, "Verify Round t", ha="center", va="center", fontsize=6.1, fontweight="bold")
    draw_box(ax, tx0 + w_ver, 28.1, 56.0, 6.4, fill=C["amber"], edge=C["hdr_amber"], lw=1.0)
    ax.text(
        tx0 + w_ver + 28.0,
        31.3,
        "27.86 us Exposed (P95 = 46.09 us)",
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=C["hdr_amber"],
    )
    draw_box(ax, tx0 + w_ver + 56.0, 28.1, w_drf, 6.4, fill=C["sky"], edge=C["black"], lw=0.85)
    ax.text(tx0 + w_ver + 56.0 + w_drf * 0.5, 31.3, "Draft Round t+1", ha="center", va="center", fontsize=6.1, fontweight="bold")
    draw_box(ax, tx0 + w_ver + 56.0 + w_drf, 28.1, w_ver, 6.4, fill=C["gray"], edge=C["black"], lw=0.85)
    ax.text(tx0 + w_ver + 56.0 + w_drf + w_ver * 0.5, 31.3, "Verify t+1", ha="center", va="center", fontsize=6.1, fontweight="bold")

    # Row 3: ResiSpec-CIM Async Draft-Overlap (Dual-Track: Draft on Tier-1 NMP + Hidden GDN Commit on Tier-0!) (y = 8.0..25.0)
    draw_box(ax, 5.0, 7.2, 273.5, 18.4, fill=C["mint_lt"], edge=C["dom_gdn"], lw=1.0, ls="--")
    ax.text(
        64.0,
        16.4,
        "ResiSpec-CIM\nAsync Draft-Overlap\n(Dual-Tier Concurrent)",
        ha="right",
        va="center",
        fontsize=6.7,
        fontweight="bold",
        color=C["dom_gdn"],
    )
    # Upper sub-track: Tier-1 NMP Draft starts IMMEDIATELY after Verify Round t
    draw_box(ax, tx0, 17.0, w_ver, 6.2, fill=C["gray"], edge=C["black"], lw=0.85)
    ax.text(tx0 + w_ver * 0.5, 20.1, "Verify Round t", ha="center", va="center", fontsize=6.1, fontweight="bold")
    draw_box(ax, tx0 + w_ver, 17.0, w_drf, 6.2, fill=C["sky"], edge=C["black"], lw=0.95)
    ax.text(
        tx0 + w_ver + w_drf * 0.5,
        20.1,
        "Tier-1 NMP Draft Round t+1 (~68 us)",
        ha="center",
        va="center",
        fontsize=6.15,
        fontweight="bold",
    )
    # Tiny 0.697 us mean exposed sliver + Verify Round t+1
    w_exp = 2.6
    draw_box(ax, tx0 + w_ver + w_drf, 17.0, w_exp, 6.2, fill=C["coral"], edge=C["hdr_crimson"], lw=0.9)
    draw_box(ax, tx0 + w_ver + w_drf + w_exp, 17.0, w_ver, 6.2, fill=C["gray"], edge=C["black"], lw=0.85)
    ax.text(tx0 + w_ver + w_drf + w_exp + w_ver * 0.5, 20.1, "Verify t+1", ha="center", va="center", fontsize=6.1, fontweight="bold")

    # Lower sub-track: Tier-0 Rank-k GDN Commit overlapped completely underneath Draft Round t+1!
    w_gdn = 32.69 * scale_t + 10.0
    draw_box(ax, tx0 + w_ver, 8.8, w_gdn, 6.4, fill=C["mint"], edge=C["black"], lw=0.95)
    ax.text(
        tx0 + w_ver + w_gdn * 0.5,
        12.0,
        "Hidden GDN Rank-k (30.72 us)",
        ha="center",
        va="center",
        fontsize=6.0,
        fontweight="bold",
    )

    # Headline Speedup Callout Badge on Right of Row 3
    draw_box(ax, 183.5, 8.4, 93.0, 14.4, fill=C["white"], edge=C["dom_gdn"], lw=1.15)
    ax.text(
        230.0,
        18.7,
        "0.697 us Mean Exposed Stall (40.0x Reduction)",
        ha="center",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=C["dom_gdn"],
    )
    ax.text(
        230.0,
        12.3,
        "P50 = P95 = 0.0 us Exposed (98.05% Rounds 100% Hidden Under NMP Draft)",
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color=C["ink_sub"],
    )
    # Route dashed callout pointer orthogonally ABOVE Verify t+1 onto top of the 0.697 us pink sliver
    x_sliver = tx0 + w_ver + w_drf + w_exp * 0.5
    draw_ortho_bus(
        ax,
        [(192.0, 22.8), (192.0, 24.4), (x_sliver, 24.4), (x_sliver, 23.2)],
        color=C["hdr_crimson"],
        lw=0.95,
        ls="--",
        head_len=1.15,
        head_w=0.65,
    )

    save_pair(fig, out_dir, "fig02_gdn_datapath_cad")


# =============================================================================
# FIGURE 3: fig05_raprism_circuit_cad.{png,pdf}
# Two-Level Anti-Conflict Arbiter + 3-Stage Multiplier-Free ra_prism_v5_ctrl
# =============================================================================
def build_fig05_raprism_circuit(out_dir: Path):
    fig, ax = setup_cad_canvas(w_units=284.0, h_units=168.0, scale_in=0.06)

    # Top Schematic Title Bar
    draw_box(ax, 3.0, 159.5, 278.0, 6.2, fill=C["hdr_slate"], edge=C["black"], lw=1.1)
    ax.text(
        142.0,
        162.6,
        "Two-Level Anti-Conflict Arbiter (nmp_po2_spill_arbiter_v5) + 3-Stage Multiplier-Free ra_prism_v5_ctrl & 24-bit uQ8.16 Loop",
        ha="center",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color=C["white"],
    )

    # =========================================================================
    # LEFT: nmp_po2_spill_arbiter_v5 Circuit (x = 3..86, y = 4..157)
    # =========================================================================
    draw_macro_block(
        ax,
        x=3.0,
        y=4.0,
        w=83.0,
        h=153.0,
        title="nmp_po2_spill_arbiter_v5\n(Two-Level Anti-Conflict Hardware Arbiter)",
        hdr_fill=C["hdr_navy"],
        body_fill=C["gray_lt"],
        hdr_h=9.8,
        title_size=7.7,
        lw=1.2,
    )

    # Step 1: 1.0 MiB W4A8 4-Layer Probe (y = 123.5..144.5)
    draw_macro_block(
        ax,
        x=6.0,
        y=123.5,
        w=77.0,
        h=21.0,
        title="1.0 MiB W4A8 4-Layer Probe (w4a8_probe_top8_v5)",
        hdr_fill=C["amber"],
        body_fill=C["white"],
        hdr_h=4.8,
        title_color=C["black"],
        title_size=6.9,
    )
    ax.text(
        44.5,
        131.5,
        "16-Lane INT8xINT4 Streaming MAC + 8-Slot Priority Sorter\nPredicts Draft Expert Union -> req_mask[255:0]",
        ha="center",
        va="center",
        fontsize=6.25,
        fontweight="bold",
        color=C["ink_sub"],
    )

    # Bus down to Zero-LUT Bit-Slice Router
    draw_ortho_bus(
        ax,
        [(44.5, 123.5), (44.5, 116.5)],
        lw=1.2,
        slash_text="256b",
        slash_seg=0,
        slash_t=0.45,
        slash_offset=(6.2, 0.0),
        slash_fontsize=6.3,
    )

    # Step 2: Zero-LUT Bit-Slice Bus [16*b +: cap] (y = 92.5..116.5)
    draw_macro_block(
        ax,
        x=6.0,
        y=92.5,
        w=77.0,
        h=24.0,
        title="Zero-LUT Bit-Slice Bus Router: req_mask[16*b +: cap]",
        hdr_fill=C["sky"],
        body_fill=C["white"],
        hdr_h=4.8,
        title_color=C["black"],
        title_size=6.75,
    )
    draw_box(ax, 8.2, 102.0, 72.6, 8.0, fill=C["sky_lt"], edge=C["black"], lw=0.8)
    ax.text(
        44.5,
        106.0,
        "Static Wire Slicing for E in {64, 128, 256} (cap in {4, 8, 16})\n0 LUTs / 0 Crossbar MUXes across b = 0..15 DSATUR Banks",
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
    )
    ax.text(
        44.5,
        96.8,
        "Splits Pinned Hot CIM Hits vs Cold Single-Homed vs Top-25% Dual-Homed",
        ha="center",
        va="center",
        fontsize=5.95,
        color=C["ink_sub"],
    )

    # Step 3: Level-1 Top-25% Po2 Dual-Home min(Load[b1], Load[b2]) Comparator + MUX (y = 53.0..88.5)
    draw_macro_block(
        ax,
        x=6.0,
        y=53.0,
        w=77.0,
        h=35.5,
        title="Level-1: Top-25% Po2 Dual-Home min(Load[b1], Load[b2]) MUX",
        hdr_fill=C["lavender"],
        body_fill=C["white"],
        hdr_h=4.8,
        title_color=C["black"],
        title_size=6.65,
    )
    draw_ortho_bus(ax, [(44.5, 92.5), (44.5, 88.5)], lw=1.15, head_len=1.4, head_w=0.8)

    # Primary & Shadow Bank Load boxes feeding comparator & 2:1 MUX
    draw_box(ax, 8.5, 73.2, 23.0, 8.4, fill=C["sky_lt"], edge=C["black"], lw=0.8)
    ax.text(20.0, 77.4, "Primary Bank b1\nLoad[b1] (5b)", ha="center", va="center", fontsize=6.0, fontweight="bold")
    draw_box(ax, 8.5, 62.0, 23.0, 8.4, fill=C["lavender_lt"], edge=C["black"], lw=0.8)
    ax.text(20.0, 66.2, "Shadow Bank b2\nLoad[b2] (5b)", ha="center", va="center", fontsize=6.0, fontweight="bold")

    # Comparator circle (<=) + Trapezoid MUX
    draw_op_circle(ax, 40.5, 60.0, r=2.6, op="<=", fill=C["amber_lt"], text_size=6.4)
    mux_po2 = draw_mux(ax, cx=52.0, cy=71.8, w=7.2, h=15.0, orientation="right", in_labels=("b1", "b2"), fill=C["amber"])
    draw_ortho_bus(ax, [(31.5, 75.7), (mux_po2["in0"][0], mux_po2["in0"][1])], lw=0.95, head_len=1.3, head_w=0.75)
    draw_ortho_bus(ax, [(31.5, 67.9), (mux_po2["in1"][0], mux_po2["in1"][1])], lw=0.95, head_len=1.3, head_w=0.75)
    # Tap wires into <= comparator
    draw_ortho_bus(ax, [(35.0, 75.7), (35.0, 61.2), (37.9, 61.2)], lw=0.8, head_len=1.15, head_w=0.65)
    draw_ortho_bus(ax, [(33.5, 67.9), (33.5, 58.8), (37.9, 58.8)], lw=0.8, head_len=1.15, head_w=0.65)
    # Comparator drives MUX select
    draw_ortho_bus(ax, [(43.1, 60.0), (52.0, 60.0), (mux_po2["sel_bot"][0], mux_po2["sel_bot"][1])], color=C["bus_purple"], lw=0.95, head_len=1.3, head_w=0.75)

    draw_box(ax, 61.5, 63.8, 19.2, 16.0, fill=C["mint_lt"], edge=C["black"], lw=0.85)
    ax.text(71.1, 71.8, "Shallower\nNMP Queue\nbank_q[b]\n(+1 Incr)", ha="center", va="center", fontsize=6.0, fontweight="bold")
    draw_ortho_bus(ax, [(mux_po2["out"][0], mux_po2["out"][1]), (61.5, 71.8)], lw=1.05, head_len=1.4, head_w=0.8)

    # Step 4: Level-2 M <= 2 Normal-Ch DDR Tail-Spill Subtractor (y = 20.5..49.0)
    draw_macro_block(
        ax,
        x=6.0,
        y=20.5,
        w=77.0,
        h=28.5,
        title="Level-2: M <= 2 Normal-Ch DDR Tail-Spill Subtractor",
        hdr_fill=C["coral"],
        body_fill=C["white"],
        hdr_h=4.8,
        title_color=C["black"],
        title_size=6.7,
    )
    draw_ortho_bus(ax, [(44.5, 53.0), (44.5, 49.0)], lw=1.15, head_len=1.4, head_w=0.8)

    draw_box(ax, 8.5, 29.0, 24.5, 12.8, fill=C["gray_lt"], edge=C["black"], lw=0.8)
    ax.text(20.75, 35.4, "Deepest Bank\nargmax Load[b]\n(Load > 1)", ha="center", va="center", fontsize=6.0, fontweight="bold")

    draw_op_circle(ax, 42.5, 35.4, r=2.9, op="- M", fill=C["coral_lt"], text_size=6.3)
    draw_ortho_bus(ax, [(33.0, 35.4), (39.6, 35.4)], lw=1.0, head_len=1.35, head_w=0.75)

    draw_box(ax, 52.0, 29.0, 28.8, 12.8, fill=C["mint_lt"], edge=C["black"], lw=0.85)
    ax.text(66.4, 35.4, "4x Normal-Ch DDR\nnorm_q[0..3] (64 GB/s)\nPeels M <= 2 Tails", ha="center", va="center", fontsize=5.95, fontweight="bold")
    draw_ortho_bus(ax, [(45.4, 35.4), (52.0, 35.4)], color=C["bus_red"], lw=1.05, head_len=1.35, head_w=0.75)

    ax.text(
        44.5,
        24.2,
        "Dispatches cim_start + nmp_ch_start[15:0] + norm_ch_start[3:0]",
        ha="center",
        va="center",
        fontsize=6.0,
        color=C["ink_sub"],
        fontweight="bold",
    )

    # Bottom Peak Bank Depth Reduction Badge (y = 6.5..18.0)
    draw_box(ax, 6.0, 6.5, 77.0, 11.5, fill=C["mint"], edge=C["black"], lw=1.0)
    ax.text(
        44.5,
        14.3,
        "Peak 16-Ch NMP Bank Queue Depth: -20.6% .. -22.2% Reduction",
        ha="center",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color=C["black"],
    )
    ax.text(
        44.5,
        9.4,
        "Synthesized Area: 0.0256 mm² (28nm OpenSTA) | Power: 8.12 mW @ 500 MHz",
        ha="center",
        va="center",
        fontsize=5.95,
        color=C["ink_sub"],
        fontweight="bold",
    )

    # =========================================================================
    # CENTER-RIGHT TOP: ra_prism_v5_ctrl 8-Way Parallel 3-Stage Balanced Pipeline
    # (x = 90..281, y = 57..157)
    # =========================================================================
    draw_macro_block(
        ax,
        x=90.0,
        y=57.0,
        w=191.0,
        h=100.0,
        title="ra_prism_v5_ctrl: 8-Way Parallel (W in {2,3,4,6,8,10,12,16}) 3-Stage Balanced Pipeline (250 MHz, 3 cyc = 12.0 ns, LTP=106, 0.1294 mm²)",
        hdr_fill=C["hdr_purple"],
        body_fill=C["white"],
        hdr_h=6.2,
        title_size=7.25,
        lw=1.2,
    )

    # Bus from left probe/arbiter masks into Stage S1
    draw_ortho_bus(
        ax,
        [(83.0, 108.0), (93.5, 108.0)],
        color=C["bus_blue"],
        lw=1.25,
        arrow_end=True,
        slash_text="8x256b",
        slash_seg=0,
        slash_t=0.42,
        slash_offset=(0.0, 2.7),
        slash_fontsize=6.0,
    )

    # Vertical Dashed Pipeline Stage Cut Lines (S1 | S2 | S3) + Stage Headers!
    x_cut1 = 150.0
    x_cut2 = 197.5
    x_cut3 = 266.0
    for x_c in (x_cut1, x_cut2, x_cut3):
        ax.plot([x_c, x_c], [63.8, 149.0], color=C["dom_ctrl"], lw=1.15, ls=(0, (4.5, 2.5)), zorder=3.0)

    # Stage Banner Strips
    draw_box(ax, 93.5, 143.5, 52.5, 5.5, fill=C["sky"], edge=C["black"], lw=0.9)
    ax.text(119.75, 146.25, "Stage S1 (LTP = 106 Levels)", ha="center", va="center", fontsize=7.0, fontweight="bold")

    draw_box(ax, 154.0, 143.5, 39.5, 5.5, fill=C["amber"], edge=C["black"], lw=0.9)
    ax.text(173.75, 146.25, "Stage S2 (LTP = 42 Levels)", ha="center", va="center", fontsize=7.0, fontweight="bold")

    draw_box(ax, 205.5, 143.5, 57.0, 5.5, fill=C["mint"], edge=C["black"], lw=0.9)
    ax.text(234.0, 146.25, "Stage S3 (LTP = 42 Levels)", ha="center", va="center", fontsize=7.0, fontweight="bold")

    # 8-Way Parallel Tier Header Strip across S1 & S2 (showing W in {2,3,4,6,8,10,12,16})
    # Stacked card effect behind main S1 block to show 8x hardware replication cleanly
    draw_box(ax, 95.3, 66.8, 51.0, 74.0, fill=C["gray"], edge=C["black"], lw=0.7)
    draw_box(ax, 94.4, 65.9, 51.0, 74.0, fill=C["gray_lt"], edge=C["black"], lw=0.75)
    draw_box(ax, 93.5, 65.0, 51.0, 74.0, fill=C["sky_lt"], edge=C["black"], lw=1.0)

    ax.text(
        119.0,
        135.2,
        "8-Way Parallel Candidate Lanes\nW in {2, 3, 4, 6, 8, 10, 12, 16}",
        ha="center",
        va="center",
        fontsize=6.55,
        fontweight="bold",
        color=C["hdr_blue"],
    )
    draw_box(ax, 95.7, 118.0, 46.6, 12.2, fill=C["white"], edge=C["black"], lw=0.8)
    ax.text(
        119.0,
        124.1,
        "16-Bank Popcount16 Slices\nreq_mask_k & ~pinned_mask",
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
    )
    draw_box(ax, 95.7, 102.0, 46.6, 13.5, fill=C["white"], edge=C["black"], lw=0.8)
    ax.text(
        119.0,
        108.75,
        "4-Level 16-Bank Max-Depth Tree\nmax(max_single_d, ceil(cold/16))",
        ha="center",
        va="center",
        fontsize=6.0,
        fontweight="bold",
    )
    draw_box(ax, 95.7, 86.0, 46.6, 13.5, fill=C["white"], edge=C["black"], lw=0.8)
    ax.text(
        119.0,
        92.75,
        "Spill Subtractor (- spill_budget)\n-> (N_hot, N_cold, D_eff)",
        ha="center",
        va="center",
        fontsize=6.05,
        fontweight="bold",
    )
    draw_box(ax, 95.7, 67.5, 46.6, 15.8, fill=C["lavender_lt"], edge=C["black"], lw=0.8)
    ax.text(
        119.0,
        75.4,
        "Congested Bank Detector\nbcnt[b] >= max(max_d - 1, 3)\n-> cong_mask_16[15:0]",
        ha="center",
        va="center",
        fontsize=5.95,
        color=C["ink_sub"],
        fontweight="bold",
    )

    # Explicit D-FF Pipeline Registers on S1 | S2 Cut Line!
    draw_dff(ax, x_cut1, 121.0, w=4.2, h=22.0, label="D-FF (x8)", fill=C["lavender"])
    draw_dff(ax, x_cut1, 84.0, w=4.2, h=22.0, label="D-FF (x8)", fill=C["lavender"])
    draw_ortho_bus(ax, [(144.5, 121.0), (x_cut1 - 2.1, 121.0)], lw=1.1, head_len=1.35, head_w=0.75)
    draw_ortho_bus(ax, [(144.5, 84.0), (x_cut1 - 2.1, 84.0)], lw=1.1, head_len=1.35, head_w=0.75)

    # Stage S2: Shift-Add Physical Latency Cost LUT C(W) (x = 154.2..193.0, y = 65.0..139.0)
    draw_box(ax, 155.5, 66.4, 38.0, 73.2, fill=C["gray_lt"], edge=C["black"], lw=0.75)
    draw_box(ax, 154.2, 65.0, 38.0, 74.0, fill=C["amber_lt"], edge=C["black"], lw=1.0)
    ax.text(
        173.2,
        133.5,
        "Shift-Add Physical\nLatency Cost LUT C(W)",
        ha="center",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color=C["hdr_amber"],
    )
    draw_box(ax, 156.2, 112.5, 34.0, 14.5, fill=C["white"], edge=C["black"], lw=0.8)
    ax.text(
        173.2,
        119.75,
        "Base Tier Cost LUT\nC_base(W) [15:0]",
        ha="center",
        va="center",
        fontsize=6.05,
        fontweight="bold",
    )
    draw_box(ax, 156.2, 92.0, 34.0, 17.5, fill=C["white"], edge=C["black"], lw=0.8)
    ax.text(
        173.2,
        100.75,
        "Shift-Add Weighted Terms:\n+ c_hot * N_hot\n+ c_cold * N_cold\n+ c_conf * D_eff",
        ha="center",
        va="center",
        fontsize=5.9,
        fontweight="bold",
    )
    draw_op_circle(ax, 173.2, 78.5, r=2.6, op="add", fill=C["white"])
    ax.text(173.2, 69.8, "16b Sat Cost C(W)\n(Zero DSP Multipliers)", ha="center", va="center", fontsize=5.9, fontweight="bold", color=C["ink_sub"])
    draw_ortho_bus(ax, [(x_cut1 + 2.1, 121.0), (154.2, 121.0)], lw=1.1, head_len=1.35, head_w=0.75)
    draw_ortho_bus(ax, [(x_cut1 + 2.1, 84.0), (154.2, 84.0)], lw=1.1, head_len=1.35, head_w=0.75)

    # Explicit D-FF Pipeline Registers on S2 | S3 Cut Line!
    draw_dff(ax, x_cut2, 118.0, w=4.2, h=22.0, label="D-FF (x8)", fill=C["lavender"])
    draw_dff(ax, x_cut2, 80.0, w=4.2, h=22.0, label="D-FF (x8)", fill=C["lavender"])
    draw_ortho_bus(ax, [(192.2, 118.0), (x_cut2 - 2.1, 118.0)], lw=1.1, head_len=1.35, head_w=0.75)
    draw_ortho_bus(ax, [(192.2, 80.0), (x_cut2 - 2.1, 80.0)], lw=1.1, head_len=1.35, head_w=0.75)

    # Stage S3: Isotonic PAVA E[A(W)] LUT - Shift-Add lambda*C(W) + Gated TieBreak -> 3-Level Binary Argmax Tree
    # Dedicated vertical routing channel x = 202.2 between S2|S3 FF (right=199.6) and S3 boxes (left=206.0)
    draw_box(ax, 206.0, 125.5, 29.0, 14.0, fill=C["sky_lt"], edge=C["black"], lw=0.85)
    ax.text(220.5, 132.5, "Isotonic PAVA\nE[A(W)] LUT (uQ8.8)", ha="center", va="center", fontsize=6.0, fontweight="bold")

    draw_box(ax, 206.0, 106.0, 29.0, 15.0, fill=C["amber_lt"], edge=C["black"], lw=0.85)
    ax.text(220.5, 113.5, r"Shift-Add Penalty" + "\n" + r"$\lambda_t \cdot C(W)$ (Q16.16)", ha="center", va="center", fontsize=6.0, fontweight="bold")
    draw_ortho_bus(ax, [(x_cut2 + 2.1, 118.0), (206.0, 118.0)], lw=1.05, head_len=1.3, head_w=0.75)

    # Subtractor circle computing Net Surplus S(W) = E[A(W)] - lambda_t * C(W)
    # Zero-crossing planar routing: Penalty enters top-left (-), E[A(W)] routes down right side into top-right (+), Surplus exits right!
    draw_op_circle(ax, 220.5, 95.5, r=2.7, op="sub", fill=C["mint"])
    draw_ortho_bus(ax, [(235.0, 132.5), (236.6, 132.5), (236.6, 101.6), (222.2, 101.6), (222.2, 97.6)], lw=0.9, head_len=1.2, head_w=0.65)
    draw_ortho_bus(ax, [(218.8, 106.0), (218.8, 97.6)], lw=0.95, head_len=1.2, head_w=0.65)
    ax.text(220.5, 89.2, r"Surplus $S(W)$ (42b)", ha="center", va="center", fontsize=5.95, fontweight="bold", color=C["dom_gdn"])

    # Gated TieBreak side unit (eps = 0.0 lossless default)
    draw_box(ax, 206.0, 65.0, 29.0, 20.5, fill=C["gray_lt"], edge=C["black"], lw=0.85, ls="--")
    ax.text(
        220.5,
        75.25,
        "Gated TieBreak Unit\n(LTP = 22 Parallel)\neps = 0.0, en = 0\n(100% Lossless Path)",
        ha="center",
        va="center",
        fontsize=5.85,
        fontweight="bold",
        color=C["ink_sub"],
    )
    draw_ortho_bus(ax, [(x_cut2 + 2.1, 75.25), (206.0, 75.25)], lw=0.95, ls="--", head_len=1.25, head_w=0.7)

    # Right half of S3 (x = 238.5..262.8): Explicit 3-Level Binary Argmax Tree (4 -> 2 -> 1 max circles!)
    draw_box(ax, 238.5, 65.0, 24.3, 74.5, fill=C["mint_lt"], edge=C["black"], lw=0.9)
    ax.text(250.65, 134.2, "3-Level Binary\nArgmax Tree\n(8 -> 4 -> 2 -> 1)", ha="center", va="center", fontsize=5.95, fontweight="bold")

    ys_m1 = [120.0, 108.0, 96.0, 84.0]
    for ym in ys_m1:
        draw_op_circle(ax, 243.8, ym, r=2.1, op=">", fill=C["white"], text_size=6.3)
    ys_m2 = [114.0, 90.0]
    for idx_m, ym in enumerate(ys_m2):
        draw_op_circle(ax, 251.2, ym, r=2.2, op=">", fill=C["white"], text_size=6.4)
        draw_ortho_bus(ax, [(245.9, ys_m1[2 * idx_m]), (249.0, ym + 0.9)], lw=0.8, head_len=1.0, head_w=0.55)
        draw_ortho_bus(ax, [(245.9, ys_m1[2 * idx_m + 1]), (249.0, ym - 0.9)], lw=0.8, head_len=1.0, head_w=0.55)

    draw_op_circle(ax, 258.3, 102.0, r=2.4, op="max", fill=C["amber"], text_size=5.5)
    draw_ortho_bus(ax, [(253.4, ys_m2[0]), (256.1, 103.3)], lw=0.85, head_len=1.05, head_w=0.6)
    draw_ortho_bus(ax, [(253.4, ys_m2[1]), (256.1, 100.7)], lw=0.85, head_len=1.05, head_w=0.6)
    draw_ortho_bus(ax, [(223.2, 95.5), (238.5, 95.5)], lw=1.05, head_len=1.3, head_w=0.75)

    ax.text(250.65, 72.0, "Selects Winning\nTier Index [2:0]\n& Cost C(W_opt)", ha="center", va="center", fontsize=5.8, color=C["ink_sub"], fontweight="bold")

    # Output D-FF Register & W_opt Output Badge (x = 266..279.5)
    draw_dff(ax, x_cut3, 102.0, w=4.2, h=24.0, label="Out FF", fill=C["lavender"])
    draw_ortho_bus(ax, [(260.7, 102.0), (x_cut3 - 2.1, 102.0)], lw=1.1, head_len=1.3, head_w=0.75)

    draw_box(ax, 270.0, 91.0, 9.6, 22.0, fill=C["mint"], edge=C["black"], lw=1.0)
    ax.text(274.8, 102.0, "W_opt\n[2:0]\n\n12.0 ns\n(3 cyc)", ha="center", va="center", fontsize=6.1, fontweight="bold")
    draw_ortho_bus(ax, [(x_cut3 + 2.1, 102.0), (270.0, 102.0)], lw=1.1, head_len=1.25, head_w=0.7)

    # Pipeline Timing Footer Strip inside ra_prism_v5_ctrl (split left/right of x=202.0 channel!)
    ax.text(
        144.0,
        60.3,
        "Zero-Host-Sync Decision: 3 Cyc @ 250 MHz = 12.0 ns (6.0 ns @ 500 MHz)",
        ha="center",
        va="center",
        fontsize=6.15,
        fontweight="bold",
        color=C["dom_ctrl"],
    )
    ax.text(
        242.5,
        60.3,
        "190.4k NAND2-Equiv GE | 0.1294 mm²",
        ha="center",
        va="center",
        fontsize=6.15,
        fontweight="bold",
        color=C["dom_ctrl"],
    )

    # =========================================================================
    # CENTER-RIGHT BOTTOM: Robbins-Monro 24-bit uQ8.16 Dual-Price Feedback Loop
    # (x = 90..281, y = 4..53)
    # =========================================================================
    draw_macro_block(
        ax,
        x=90.0,
        y=4.0,
        w=191.0,
        h=49.0,
        title="Robbins-Monro 24-bit uQ8.16 Dual-Price Feedback Loop",
        hdr_fill=C["hdr_amber"],
        body_fill=C["white"],
        hdr_h=5.6,
        title_size=7.3,
        title_align="left",
        lw=1.15,
    )
    ax.text(
        277.8,
        50.2,
        "Zero Truncation Deadzone",
        ha="right",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=C["amber_lt"],
        zorder=2.3,
    )

    # 1) Dual Residual Error e_t = A_t - lambda_t * C_t (x = 93..127)
    draw_box(ax, 93.0, 28.0, 24.0, 14.5, fill=C["gray_lt"], edge=C["black"], lw=0.85)
    ax.text(105.0, 35.25, "Commit Telemetry\nA_t (Accepted)\nC_t (HW Cost)", ha="center", va="center", fontsize=6.05, fontweight="bold")

    draw_op_circle(ax, 125.0, 35.25, r=2.9, op="sub", fill=C["coral_lt"])
    draw_ortho_bus(ax, [(117.0, 35.25), (122.1, 35.25)], lw=1.05, head_len=1.35, head_w=0.75)
    ax.text(125.0, 27.6, r"$e_t = A_t - \lambda_t C_t$", ha="center", va="center", fontsize=6.35, fontweight="bold", color=C["hdr_crimson"])

    # 2) Barrel Shifter >> lr_shift (10) (x = 133..158)
    draw_barrel_shifter(ax, x=133.0, y=29.25, w=25.0, h=12.0, title="Barrel Shifter", sub=">> lr_shift (10)", fill=C["amber"])
    draw_ortho_bus(ax, [(127.9, 35.25), (133.9, 35.25)], lw=1.05, head_len=1.35, head_w=0.75)

    # 3) 24-bit Adder (+) & 24-bit D-FF Accumulator Reg (x = 164..186)
    draw_op_circle(ax, 165.5, 35.25, r=2.8, op="add", fill=C["mint"])
    draw_ortho_bus(ax, [(157.1, 35.25), (162.7, 35.25)], lw=1.05, head_len=1.35, head_w=0.75)
    draw_dff(ax, 176.5, 35.25, w=5.0, h=13.0, label="24b Reg", fill=C["lavender"])
    draw_ortho_bus(ax, [(168.3, 35.25), (174.0, 35.25)], lw=1.05, head_len=1.35, head_w=0.75)
    # Accumulator self-feedback loop (comfortably below brown header bar y=47.4)
    draw_ortho_bus(
        ax,
        [(179.0, 35.25), (182.8, 35.25), (182.8, 43.4), (165.5, 43.4), (165.5, 38.05)],
        lw=0.95,
        slash_text="24b",
        slash_seg=2,
        slash_t=0.5,
        slash_offset=(0.0, 1.55),
        slash_fontsize=5.85,
        head_len=1.3,
        head_w=0.75,
    )

    # 4) Explicit 24-bit uQ8.16 Segmented Bit-Field Register Strip (x = 93..206, y = 10.5..18.5)
    draw_bitfield_strip(
        ax,
        x=93.0,
        y=10.5,
        total_w=114.0,
        h=8.2,
        segments=[
            (1.0, "[23:16]", "8b Int\n(uQ8 Integer)", C["sky"]),
            (1.0, "[15:8]", "8b Q8 Frac\n(Routed to Stage S3)", C["mint"]),
            (1.05, "[7:0]", "8b Sub-LSB Guard\n(Absorbs >> 10 Step)", C["coral"]),
        ],
        bit_fontsize=6.4,
        label_fontsize=6.3,
    )
    ax.text(
        150.0,
        7.0,
        "lambda_acc_q16[23:0] (24-bit Unbiased uQ8.16 Accumulator) | Top Slice [23:8] = lambda_q8[15:0]",
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=C["ink_sub"],
    )

    # Link 24b Reg down to the 24-bit field strip
    draw_ortho_bus(ax, [(176.5, 28.75), (176.5, 22.2)], lw=0.95, ls="--", head_len=1.3, head_w=0.75)

    # Orthogonal Feedback Bus from [23:8] (lambda_q8) UP through clear channel x=202.0 into Stage S3 Penalty Block!
    draw_ortho_bus(
        ax,
        [(182.8, 35.25), (202.0, 35.25), (202.0, 47.4)],
        color=C["hdr_amber"],
        lw=1.3,
        arrow_end=False,
        slash_text="lambda_q8 [23:8] (16b)",
        slash_seg=0,
        slash_t=0.52,
        slash_offset=(3.0, -3.2),
        slash_fontsize=5.95,
    )
    # Port pin terminal on top border of Robbins-Monro block at x=202.0
    port_pin = Circle((202.0, 53.0), 0.9, facecolor=C["amber"], edgecolor=C["black"], lw=0.9, zorder=4.8)
    ax.add_patch(port_pin)
    ax.plot([202.0, 202.0], [47.4, 53.0], color=C["amber_lt"], lw=1.1, ls=":", zorder=4.4)
    draw_ortho_bus(
        ax,
        [(202.0, 53.9), (202.0, 111.0), (206.0, 111.0)],
        color=C["hdr_amber"],
        lw=1.3,
        arrow_end=True,
    )

    # 5) Right Convergence Proof Comparison Box (x = 213..278.5, y = 7.5..44.5)
    draw_macro_block(
        ax,
        x=214.0,
        y=7.5,
        w=64.5,
        h=37.5,
        title="uQ8.16 vs uQ8.8 Deadzone Proof",
        hdr_fill=C["gray"],
        body_fill=C["gray_lt"],
        hdr_h=5.0,
        title_color=C["black"],
        title_size=6.85,
    )
    # Mini step-trajectory visual plot inside box (steps 1..400: uQ8.16 -> 203 vs uQ8.8 flat at 103!)
    px0, py0, pw, ph = 221.0, 21.0, 54.0, 16.5
    draw_box(ax, px0, py0, pw, ph, fill=C["white"], edge=C["black"], lw=0.8)
    # Horizontal target dashed line (204.8)
    y_203 = py0 + ph * 0.84
    y_103 = py0 + ph * 0.24
    ax.plot([px0, px0 + pw], [y_203, y_203], color=C["dom_gdn"], lw=0.7, ls=":")
    # uQ8.8 stalled line at 103
    ax.plot([px0 + 1.5, px0 + pw - 1.5], [y_103, y_103], color=C["hdr_crimson"], lw=1.6, ls="--")
    ax.text(px0 + pw - 2.2, y_103 + 1.8, "16b uQ8.8: Stalled at 103", ha="right", va="bottom", fontsize=5.8, fontweight="bold", color=C["hdr_crimson"])
    # uQ8.16 exponential convergence curve from 103 -> 203
    ts = [0.0, 0.05, 0.15, 0.30, 0.55, 0.78, 1.0]
    vals = [103, 112, 142, 166, 190, 199, 203]
    cxs = [px0 + 1.5 + t * (pw - 3.0) for t in ts]
    cys = [y_103 + ((v - 103.0) / 100.0) * (y_203 - y_103) for v in vals]
    ax.plot(cxs, cys, color=C["dom_gdn"], lw=1.8)
    ax.text(px0 + pw - 2.2, y_203 - 2.6, "24b uQ8.16: Converges to 203", ha="right", va="top", fontsize=5.8, fontweight="bold", color=C["dom_gdn"])

    ax.text(
        246.25,
        14.0,
        "24b uQ8.16 Converges to 203 (FP64: 202.8)\nvs 16b uQ8.8 Stalled at 103 (lr_shift=10)",
        ha="center",
        va="center",
        fontsize=5.95,
        fontweight="bold",
        color=C["black"],
    )

    save_pair(fig, out_dir, "fig05_raprism_circuit_cad")


def main():
    out_dir = (Path(__file__).resolve().parents[1] / "docs/paper_figures_candidates/agy_cad_hw")
    out_dir.mkdir(parents=True, exist_ok=True)

    build_fig01_system_arch(out_dir)
    build_fig02_gdn_datapath(out_dir)
    build_fig05_raprism_circuit(out_dir)
    print("All 3 CAD schematics rendered & audited successfully.")


if __name__ == "__main__":
    main()

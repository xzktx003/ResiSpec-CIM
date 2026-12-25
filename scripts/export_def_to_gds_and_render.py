#!/usr/bin/env python3
"""Merge OpenROAD routed DEF + NanGate45 standard-cell GDSII into verified binary .gds + die layout PNG."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gdstk
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# FreePDK45 / NanGate45 layer/datatype map matching hw_pdk/nangate45/FreePDK45.lyp
GDS_LAYER_MAP: Dict[str, Tuple[int, int]] = {
    "active": (1, 0),
    "pwell": (2, 0),
    "nwell": (3, 0),
    "nimplant": (4, 0),
    "pimplant": (5, 0),
    "vtg": (6, 0),
    "vth": (7, 0),
    "thkox": (8, 0),
    "poly": (9, 0),
    "contact": (10, 0),
    "metal1": (11, 0),
    "via1": (12, 0),
    "metal2": (13, 0),
    "via2": (14, 0),
    "metal3": (15, 0),
    "via3": (16, 0),
    "metal4": (17, 0),
    "via4": (18, 0),
    "metal5": (19, 0),
    "via5": (20, 0),
    "metal6": (21, 0),
    "via6": (22, 0),
    "metal7": (23, 0),
    "via7": (24, 0),
    "metal8": (25, 0),
    "via8": (26, 0),
    "metal9": (27, 0),
    "via9": (28, 0),
    "metal10": (29, 0),
    "outline": (235, 0),
}

METAL_DEFAULT_WIDTH_UM: Dict[str, float] = {
    "metal1": 0.07,
    "metal2": 0.07,
    "metal3": 0.07,
    "metal4": 0.14,
    "metal5": 0.14,
    "metal6": 0.14,
    "metal7": 0.40,
    "metal8": 0.40,
    "metal9": 0.80,
    "metal10": 0.80,
}

# DEF orient -> (x_reflection, rotation_rad) before translation adjustment by transformed bbox min
DEF_ORIENT_XFORM: Dict[str, Tuple[bool, float]] = {
    "N": (False, 0.0),
    "S": (False, math.pi),
    "W": (False, math.pi / 2.0),
    "E": (False, -math.pi / 2.0),
    "FS": (True, 0.0),
    "FN": (True, math.pi),
    "FW": (True, -math.pi / 2.0),
    "FE": (True, math.pi / 2.0),
}


def _xform_bbox(
    bbox: Tuple[Tuple[float, float], Tuple[float, float]],
    x_refl: bool,
    rot_rad: float,
) -> Tuple[float, float, float, float]:
    (x0, y0), (x1, y1) = bbox
    cr = math.cos(rot_rad)
    sr = math.sin(rot_rad)
    xs, ys = [], []
    for x in (x0, x1):
        for y in (y0, y1):
            yr = -y if x_refl else y
            xr = x * cr - yr * sr
            yn = x * sr + yr * cr
            xs.append(xr)
            ys.append(yn)
    return min(xs), min(ys), max(xs), max(ys)


def _via_layer_from_name(vname: str) -> Tuple[str, float]:
    s = vname.lower()
    m = re.search(r"via(\d+)", s)
    if m:
        idx = int(m.group(1))
        w = 0.07 if idx <= 3 else (0.14 if idx <= 6 else 0.36)
        return f"via{min(9, max(1, idx))}", w
    return "via1", 0.07


def parse_def_file(def_path: Path) -> Dict[str, Any]:
    txt = def_path.read_text(encoding="utf-8")
    m_unit = re.search(r"UNITS\s+DISTANCE\s+MICRONS\s+(\d+)", txt)
    dbu = float(m_unit.group(1)) if m_unit else 2000.0

    m_die = re.search(r"DIEAREA\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)", txt)
    if m_die:
        die_um = tuple(float(m_die.group(i)) / dbu for i in range(1, 5))
    else:
        die_um = (0.0, 0.0, 100.0, 100.0)

    components: List[Tuple[str, str, float, float, str]] = []
    m_comp = re.search(r"COMPONENTS\s+\d+\s*;(.*?)END COMPONENTS", txt, flags=re.S)
    if m_comp:
        for stmt in m_comp.group(1).split(";"):
            mc = re.search(
                r"-\s+(\S+)\s+(\S+).*?\+\s*(?:PLACED|FIXED|COVER)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\w+)",
                stmt,
                flags=re.S,
            )
            if mc:
                components.append((
                    mc.group(1),
                    mc.group(2),
                    float(mc.group(3)) / dbu,
                    float(mc.group(4)) / dbu,
                    mc.group(5).upper(),
                ))

    pins: List[Tuple[str, str, float, float, float, float]] = []
    m_pins = re.search(r"PINS\s+\d+\s*;(.*?)END PINS", txt, flags=re.S)
    if m_pins:
        for stmt in m_pins.group(1).split(";"):
            mp = re.search(
                r"-\s+(\S+).*?\+\s+LAYER\s+(\S+)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\).*?\+\s*(?:PLACED|FIXED)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)",
                stmt,
                flags=re.S,
            )
            if mp:
                px = float(mp.group(7)) / dbu
                py = float(mp.group(8)) / dbu
                x0 = px + float(mp.group(3)) / dbu
                y0 = py + float(mp.group(4)) / dbu
                x1 = px + float(mp.group(5)) / dbu
                y1 = py + float(mp.group(6)) / dbu
                pins.append((mp.group(1), mp.group(2).lower(), x0, y0, x1, y1))

    # Parse routed metal segments and vias from NETS + SPECIALNETS
    segments: List[Tuple[str, float, float, float, float, float]] = []
    vias: List[Tuple[str, float, float, float]] = []
    for sec_name in ("SPECIALNETS", "NETS"):
        m_nets = re.search(rf"\b{sec_name}\s+\d+\s*;(.*?)END\s+{sec_name}", txt, flags=re.S)
        if not m_nets:
            continue
        for stmt in m_nets.group(1).split(";"):
            # Split by NEW or + ROUTED / + FIXED / + COVER clauses
            clauses = re.split(r"\+\s*(?:ROUTED|FIXED|COVER)\s+|\bNEW\b\s+", stmt)
            for cl in clauses[1:]:
                cl = cl.strip()
                if not cl:
                    continue
                toks = cl.split()
                if not toks:
                    continue
                layer = toks[0].lower()
                if layer not in METAL_DEFAULT_WIDTH_UM:
                    continue
                idx = 1
                width = METAL_DEFAULT_WIDTH_UM[layer]
                if sec_name == "SPECIALNETS" and idx < len(toks) and toks[idx].isdigit():
                    width = max(width, float(toks[idx]) / dbu)
                    idx += 1
                # Walk points ( x y [ext] ) ... [via]
                pts: List[Tuple[float, float]] = []
                rest = " ".join(toks[idx:])
                cur_x: Optional[float] = None
                cur_y: Optional[float] = None
                for m_pt in re.finditer(r"\(\s*([^\s\)]+)\s+([^\s\)]+)(?:\s+[^\s\)]+)?\s*\)|([A-Za-z0-9_]+)", rest):
                    if m_pt.group(1) is not None:
                        sx, sy = m_pt.group(1), m_pt.group(2)
                        nx = cur_x if sx == "*" else (float(sx) / dbu)
                        ny = cur_y if sy == "*" else (float(sy) / dbu)
                        if nx is not None and ny is not None:
                            if pts:
                                px0, py0 = pts[-1]
                                if (px0 != nx) or (py0 != ny):
                                    segments.append((layer, px0, py0, nx, ny, width))
                            pts.append((nx, ny))
                            cur_x, cur_y = nx, ny
                    elif m_pt.group(3) is not None and pts:
                        tag = m_pt.group(3)
                        if "via" in tag.lower() or "M" in tag:
                            vlayer, vw = _via_layer_from_name(tag)
                            vias.append((vlayer, pts[-1][0], pts[-1][1], vw))

    return {
        "dbu": dbu,
        "die_um": die_um,
        "components": components,
        "pins": pins,
        "segments": segments,
        "vias": vias,
    }


def export_def_to_gds(
    def_path: Path,
    stdcell_gds_path: Path,
    out_gds_path: Path,
    out_png_path: Path,
    top_name: str,
    out_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    parsed = parse_def_file(def_path)
    src_lib = gdstk.read_gds(str(stdcell_gds_path))
    cell_map = {c.name: c for c in src_lib.cells}

    out_lib = gdstk.Library(name=top_name, unit=1e-6, precision=1e-10)
    imported: Dict[str, gdstk.Cell] = {}
    bbox_cache: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {}

    def _get_cell(cname: str) -> Optional[gdstk.Cell]:
        if cname in imported:
            return imported[cname]
        if cname not in cell_map:
            return None
        copied = cell_map[cname].copy(cname, deep_copy=True)
        out_lib.add(copied)
        imported[cname] = copied
        bb = copied.bounding_box()
        if bb is not None:
            bbox_cache[cname] = bb
        return copied

    top = out_lib.new_cell(top_name)
    x0, y0, x1, y1 = parsed["die_um"]
    top.add(gdstk.rectangle((x0, y0), (x1, y1), layer=235, datatype=0))

    comp_rects_for_plot: List[Tuple[float, float, float, float, str]] = []
    placed_refs = 0
    for _, cname, px, py, orient in parsed["components"]:
        cell = _get_cell(cname)
        if cell is None:
            continue
        x_refl, rot_rad = DEF_ORIENT_XFORM.get(orient, (False, 0.0))
        bb = bbox_cache.get(cname)
        if bb is not None:
            mx0, my0, mx1, my1 = _xform_bbox(bb, x_refl, rot_rad)
            ox, oy = px - mx0, py - my0
            if len(comp_rects_for_plot) < 12000:
                comp_rects_for_plot.append((px, py, mx1 - mx0, my1 - my0, cname))
        else:
            ox, oy = px, py
        ref = gdstk.Reference(cell, origin=(ox, oy), rotation=rot_rad, x_reflection=x_refl)
        top.add(ref)
        placed_refs += 1

    wire_count = 0
    for layer, sx0, sy0, sx1, sy1, w in parsed["segments"]:
        gl, gdt = GDS_LAYER_MAP.get(layer, (13, 0))
        hw = 0.5 * w
        if abs(sx0 - sx1) >= abs(sy0 - sy1):
            bx0, bx1 = min(sx0, sx1) - hw, max(sx0, sx1) + hw
            by0, by1 = sy0 - hw, sy0 + hw
        else:
            bx0, bx1 = sx0 - hw, sx0 + hw
            by0, by1 = min(sy0, sy1) - hw, max(sy0, sy1) + hw
        top.add(gdstk.rectangle((bx0, by0), (bx1, by1), layer=gl, datatype=gdt))
        wire_count += 1

    via_count = 0
    for vlayer, vx, vy, vw in parsed["vias"]:
        gl, gdt = GDS_LAYER_MAP.get(vlayer, (12, 0))
        hw = 0.5 * vw
        top.add(gdstk.rectangle((vx - hw, vy - hw), (vx + hw, vy + hw), layer=gl, datatype=gdt))
        via_count += 1

    for pname, player, px0, py0, px1, py1 in parsed["pins"]:
        gl, gdt = GDS_LAYER_MAP.get(player, (15, 0))
        top.add(gdstk.rectangle((px0, py0), (px1, py1), layer=gl, datatype=gdt))
        top.add(gdstk.Label(pname, (0.5 * (px0 + px1), 0.5 * (py0 + py1)), layer=gl, texttype=0))

    out_gds_path.parent.mkdir(parents=True, exist_ok=True)
    out_lib.write_gds(str(out_gds_path))

    # Re-read written binary GDSII file to certify self-consistency and integrity
    verif = gdstk.read_gds(str(out_gds_path))
    verif_top = [c for c in verif.cells if c.name == top_name]
    if not verif_top:
        raise RuntimeError(f"GDS verification failed: top cell {top_name} missing in {out_gds_path}")
    vbb = verif_top[0].bounding_box()
    flat_polys = len(verif_top[0].get_polygons(apply_repetitions=False))
    flat_refs = len(verif_top[0].references)

    # Render physical die layout preview PNG
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 6.2), dpi=220)
    ax.set_facecolor("#0c111b")
    die_w = max(1.0, x1 - x0)
    die_h = max(1.0, y1 - y0)
    ax.add_patch(Rectangle((x0, y0), die_w, die_h, facecolor="#111827", edgecolor="#e2e8f0", linewidth=1.2))

    # Draw standard cells colored by function (FFs gold, buffers cyan, combinational slate-blue)
    for rx, ry, rw, rh, cname in comp_rects_for_plot:
        if "FILLCELL" in cname:
            col, alp = "#1e293b", 0.35
        elif "DFF" in cname:
            col, alp = "#f59e0b", 0.85
        elif "CLKBUF" in cname or "BUF" in cname or "INV" in cname:
            col, alp = "#06b6d4", 0.72
        else:
            col, alp = "#3b82f6", 0.65
        ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor=col, edgecolor="none", alpha=alp))

    # Draw routed wires stratified by metal layer (sample if huge)
    layer_colors = {
        "metal1": ("#22c55e", 0.25, 0.35),
        "metal2": ("#ef4444", 0.32, 0.40),
        "metal3": ("#38bdf8", 0.38, 0.45),
        "metal4": ("#a855f7", 0.55, 0.55),
        "metal5": ("#facc15", 0.75, 0.65),
        "metal6": ("#fb7185", 0.85, 0.75),
        "metal7": ("#f97316", 1.1, 0.85),
        "metal8": ("#e879f9", 1.2, 0.85),
    }
    segs = parsed["segments"]
    stride = max(1, len(segs) // 18000)
    for layer, sx0, sy0, sx1, sy1, _ in segs[::stride]:
        c, lw, al = layer_colors.get(layer, ("#94a3b8", 0.3, 0.35))
        ax.plot([sx0, sx1], [sy0, sy1], color=c, linewidth=lw, alpha=al, solid_capstyle="butt")

    for _, _, px0, py0, px1, py1 in parsed["pins"]:
        ax.add_patch(Rectangle((px0 - 0.3, py0 - 0.3), max(0.6, px1 - px0 + 0.6), max(0.6, py1 - py0 + 0.6),
                               facecolor="#f43f5e", edgecolor="white", linewidth=0.35, zorder=5))

    ax.set_xlim(x0 - 0.03 * die_w, x1 + 0.03 * die_w)
    ax.set_ylim(y0 - 0.03 * die_h, y1 + 0.03 * die_h)
    ax.set_aspect("equal")
    ax.set_xlabel("X (um)")
    ax.set_ylabel("Y (um)")
    ax.set_title(f"{top_name} Physical GDSII Layout (NanGate 45nm)\n{die_w:.1f} x {die_h:.1f} um | {placed_refs:,} cells | {wire_count:,} wires", fontsize=10)
    fig.tight_layout()
    fig.savefig(str(out_png_path), dpi=220)
    plt.close(fig)

    summary = {
        "top_name": top_name,
        "def_path": str(def_path),
        "gds_path": str(out_gds_path),
        "gds_bytes": out_gds_path.stat().st_size,
        "png_path": str(out_png_path),
        "die_width_um": round(die_w, 3),
        "die_height_um": round(die_h, 3),
        "die_area_um2": round(die_w * die_h, 2),
        "stdcell_refs": placed_refs,
        "unique_stdcells": len(imported),
        "routed_wire_segments": wire_count,
        "routed_vias": via_count,
        "pins_placed": len(parsed["pins"]),
        "verified_gds_cells": len(verif.cells),
        "verified_top_refs": flat_refs,
        "verified_top_polygons": flat_polys,
        "verified_bbox_um": [
            [round(float(vbb[0][0]), 3), round(float(vbb[0][1]), 3)],
            [round(float(vbb[1][0]), 3), round(float(vbb[1][1]), 3)],
        ] if vbb is not None else None,
    }
    if out_json_path is not None:
        out_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--def", dest="def_path", required=True)
    ap.add_argument("--stdcell-gds", required=True)
    ap.add_argument("--out-gds", required=True)
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--top-name", required=True)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    summary = export_def_to_gds(
        Path(args.def_path),
        Path(args.stdcell_gds),
        Path(args.out_gds),
        Path(args.out_png),
        args.top_name,
        Path(args.out_json) if args.out_json else None,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

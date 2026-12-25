#!/usr/bin/env python3
"""Run Yosys 0.71 RTL synthesis on v5.0 dual hardware modules:
  1. rtl/ra_prism_v5_ctrl.v    (8-Way 3-Stage Pipelined uQ8.16 + Gated Congestion Tie-Break)
  2. rtl/gdn_rankk_commit_v5.v (Closed Setup-to-Stream Rank-k GDN State Commit + MAC16)
Outputs results/v50/yosys_v50_dual_rtl_synth.json and detailed Yosys logs.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
YOSYS_BIN = ROOT / ".venv/bin/yowasp-yosys"
OUT_DIR = ROOT / "results/v50"
OUT_JSON = OUT_DIR / "yosys_v50_dual_rtl_synth.json"

GE_WEIGHTS = {
    "$_NOT_": 0.5,
    "$_BUF_": 0.5,
    "$_NAND_": 1.0,
    "$_NOR_": 1.0,
    "$_AND_": 1.5,
    "$_OR_": 1.5,
    "$_ANDNOT_": 1.5,
    "$_ORNOT_": 1.5,
    "$_XOR_": 2.5,
    "$_XNOR_": 2.5,
    "$_MUX_": 2.5,
    "$_AOI3_": 1.5,
    "$_OAI3_": 1.5,
    "$_AOI4_": 2.0,
    "$_OAI4_": 2.0,
}


def synth_module(rtl_path: Path, top_module: str, stage_submodules: List[str], log_path: Path) -> Dict[str, Any]:
    ys_cmd = (
        f"read_verilog {rtl_path}; "
        f"synth -top {top_module} -flatten -noabc; "
        "opt -full; ltp -noff; stat"
    )
    proc = subprocess.run(
        [str(YOSYS_BIN), "-p", ys_cmd],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")

    m_stat = re.search(r"Printing statistics\.(.*)$", proc.stdout, re.S)
    stat_tail = m_stat.group(1) if m_stat else proc.stdout
    m_top = re.search(rf"=== {re.escape(top_module)} ===(.*?)(?:\nEnd of script|\Z)", stat_tail, re.S)
    block = m_top.group(1) if m_top else stat_tail

    cells: Dict[str, int] = {}
    total_cells = None
    for line in block.splitlines():
        m_tot = re.search(r"(\d+)\s+cells\s*$", line)
        if m_tot:
            total_cells = int(m_tot.group(1))
        m_cell = re.match(r"^\s*(\d+)\s+(\$_[A-Z0-9_]+_)\s*$", line)
        if m_cell:
            cells[m_cell.group(2)] = int(m_cell.group(1))

    total_ge = 0.0
    dff_count = 0
    for ctype, cnt in cells.items():
        if "DFF" in ctype:
            dff_count += cnt
            total_ge += cnt * 6.0
        else:
            total_ge += cnt * GE_WEIGHTS.get(ctype, 2.0)

    area_um2_28nm = total_ge * 0.45
    area_mm2_28nm = area_um2_28nm / 1e6
    power_mw_500mhz = (total_ge / 1000.0) * 0.35

    m_ltp = re.search(rf"Longest topological path in {re.escape(top_module)} \(length=(\d+)\)", proc.stdout)
    ltp_levels = int(m_ltp.group(1)) if m_ltp else None

    stage_depths: Dict[str, int | None] = {}
    for mod in stage_submodules:
        p_st = subprocess.run(
            [str(YOSYS_BIN), "-p", f"read_verilog {rtl_path}; synth -top {mod} -flatten -noabc; opt -full; ltp -noff"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        m_s = re.search(rf"Longest topological path in {re.escape(mod)} \(length=(\d+)\)", p_st.stdout)
        stage_depths[mod] = int(m_s.group(1)) if m_s else None

    return {
        "top_module": top_module,
        "rtl_path": str(rtl_path.relative_to(ROOT)),
        "ltp_gate_levels_reg2reg": ltp_levels,
        "critical_path_ns_est_28nm": round(float(ltp_levels) * 0.018, 3) if ltp_levels is not None else None,
        "meets_500mhz_timing": bool(ltp_levels is not None and float(ltp_levels) * 0.018 < 2.0),
        "stage_ltp_levels": stage_depths,
        "total_std_logic_cells": sum(cells.values()),
        "total_yosys_reported_cells_incl_scopeinfo": total_cells,
        "dff_count": dff_count,
        "cell_breakdown": cells,
        "estimated_nand2_equiv_gates": round(total_ge, 1),
        "projected_28nm_area_um2": round(area_um2_28nm, 2),
        "projected_28nm_area_mm2": round(area_mm2_28nm, 6),
        "projected_500mhz_power_mw": round(power_mw_500mhz, 4),
        "single_cycle_energy_pj_at_500mhz": round(power_mw_500mhz * 2.0, 4),
        "log_path": str(log_path.relative_to(ROOT)),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ra_v5 = synth_module(
        ROOT / "rtl/ra_prism_v5_ctrl.v",
        "ra_prism_v5_ctrl",
        ["tier_depth_stage1_v5", "tier_cost_stage2_v5", "tier_surplus_stage3_v5", "congestion_tiebreak_unit_v5"],
        OUT_DIR / "yosys_ra_prism_v5_synth.log",
    )
    ra_v5["num_parallel_tiers"] = 8
    ra_v5["pipeline_stages"] = 3
    ra_v5["decision_cycles"] = 3
    ra_v5["decision_latency_ns_at_500mhz"] = 6.0
    ra_v5["decision_energy_pj_at_500mhz"] = round(ra_v5["projected_500mhz_power_mw"] * 6.0, 4)

    gdn_core = synth_module(
        ROOT / "rtl/gdn_rankk_commit_v5.v",
        "gdn_rankk_commit_v5",
        ["gdn_rankk_replay_mac16_v5"],
        OUT_DIR / "yosys_gdn_rankk_commit_v5_synth.log",
    )
    mac16_only = synth_module(
        ROOT / "rtl/gdn_rankk_commit_v5.v",
        "gdn_rankk_replay_mac16_v5",
        [],
        OUT_DIR / "yosys_gdn_mac16_slice_v5_synth.log",
    )

    n_slices = 64
    n_lanes = n_slices * 16
    sram_bw_gbps = n_lanes * 0.5  # 1024 B/cycle per dir @ 500 MHz = 512 GB/s R + 512 GB/s W = 1,024 GB/s 1R1W
    fp8_state_bytes = 30 * 32 * 128 * 128 * 1
    # MXFP6 = 6-bit payload (0.75 B/elem) + 1 byte E8M0 shared exponent per 32 elems (1/32 B/elem) = 0.78125 B/elem
    mxfp6_state_bytes = int(round(fp8_state_bytes * (0.75 + 1.0 / 32.0)))  # 12,288,000 B = 11.71875 MiB
    fp8_beats_per_pass = fp8_state_bytes // n_lanes      # 15,360 beats
    # Fixed 1,024-lane MXFP6 processes 1,024 elems/cycle -> STILL 15,360 beats (30.720 us/pass)!
    mxfp6_fixed1024_beats_per_pass = fp8_beats_per_pass
    # Widened 82-slice (1,312-lane) engine matches 512 GB/s I/O rate (~12,000 beats = 24.000 us/pass)
    n_slices_mxfp6_wide = 82
    mxfp6_1312lane_beats_per_pass = int(round(mxfp6_state_bytes / float(n_lanes)))  # 12,000 beats
    fp8_pass_lat_us = (fp8_beats_per_pass * 2.0) / 1000.0
    mxfp6_fixed1024_pass_lat_us = fp8_pass_lat_us
    mxfp6_1312lane_pass_lat_us = (mxfp6_1312lane_beats_per_pass * 2.0) / 1000.0

    # 30-layer Rank-1 Delta-Log for W_max=16:
    # 16 * 30 * ((16*128 + 32*128)*1B + 32*4B) = 16 * 30 * 6,272 B = 3,010,560 B = 2.87109375 MiB
    deltalog_bytes = 16 * 30 * ((16 * 128 + 32 * 128) * 1 + 32 * 4)
    mib = 1024.0 * 1024.0
    deltalog_mib = round(deltalog_bytes / mib, 4)
    fp8_anchor_mib = round(fp8_state_bytes / mib, 4)
    mxfp6_anchor_mib = round(mxfp6_state_bytes / mib, 4)
    fp8_hybrid_kv_mib = round((24.0 * mib - fp8_state_bytes - deltalog_bytes) / mib, 4)
    mxfp6_hybrid_kv_mib = round((24.0 * mib - mxfp6_state_bytes - deltalog_bytes) / mib, 4)
    dual_33mb_total_mib = round((2 * fp8_state_bytes + deltalog_bytes) / mib, 4)

    array_1024_ge = round(
        gdn_core["estimated_nand2_equiv_gates"] + (n_slices - 1) * mac16_only["estimated_nand2_equiv_gates"], 1
    )
    yosys_ge_area_mm2 = round((array_1024_ge * 0.45) / 1e6, 6)
    yosys_peak_power_mw = round((array_1024_ge / 1000.0) * 0.35, 4)
    # Reconciled OpenSTA 28nm calibrated projection: 1 * 0.0743 + 63 * 0.0711 = 4.5536 mm2; empirical VCD power: 64 * 13.67 = 874.88 mW @ 500 MHz
    opensta_28nm_area_mm2 = 4.5536
    opensta_28nm_vcd_power_mw = 874.88
    array_1024_area_mm2 = opensta_28nm_area_mm2
    array_1024_power_mw = yosys_peak_power_mw

    combined_rtl_area_mm2 = round(ra_v5["projected_28nm_area_mm2"] + array_1024_area_mm2, 6)
    combined_rtl_ge = round(ra_v5["estimated_nand2_equiv_gates"] + array_1024_ge, 1)

    out = {
        "tool": "yowasp-yosys 0.71 (synth -flatten -noabc; opt -full; ltp -noff; stat)",
        "ra_prism_v5_ctrl": ra_v5,
        "gdn_rankk_commit_v5_1slice_ctrl": gdn_core,
        "gdn_replay_mac16_v5_slice": mac16_only,
        "gdn_commit_1024lane_4cluster_projection": {
            "num_mac16_slices": n_slices,
            "total_lanes_parallel": n_lanes,
            "multipliers_per_cycle_rank8": n_lanes * 9,
            "k_unroll_per_pass": 8,
            "sram_bandwidth_bytes_per_cycle": n_lanes,
            "sram_bandwidth_bytes_per_cycle_per_dir": n_lanes,
            "sram_bandwidth_gbps_at_500mhz": sram_bw_gbps,
            "sram_1r1w_agg_bandwidth_gbps_at_500mhz": 2.0 * sram_bw_gbps,
            "fp8_single_state_bytes": fp8_state_bytes,
            "fp8_single_state_mib": fp8_anchor_mib,
            "fp8_rmw_beats_per_pass": fp8_beats_per_pass,
            "fp8_single_pass_lat_us_at_500mhz": round(fp8_pass_lat_us, 3),
            "mxfp6_single_state_bytes": mxfp6_state_bytes,
            "mxfp6_single_state_mib": mxfp6_anchor_mib,
            "mxfp6_rmw_beats_per_pass": mxfp6_fixed1024_beats_per_pass,
            "mxfp6_single_pass_lat_us_at_500mhz": round(mxfp6_fixed1024_pass_lat_us, 3),
            "mxfp6_1312lane_slices": n_slices_mxfp6_wide,
            "mxfp6_1312lane_rmw_beats_per_pass": mxfp6_1312lane_beats_per_pass,
            "mxfp6_1312lane_pass_lat_us_at_500mhz": round(mxfp6_1312lane_pass_lat_us, 3),
            "deltalog_fifo_bytes": deltalog_bytes,
            "deltalog_fifo_mib": deltalog_mib,
            "fp8_24mb_hybrid_kv_mib": fp8_hybrid_kv_mib,
            "mxfp6_24mb_hybrid_kv_mib": mxfp6_hybrid_kv_mib,
            "dual_bank_33mb_total_mib": dual_33mb_total_mib,
            "sram_24mb_6t_area_mm2": 12.0,
            "estimated_nand2_equiv_gates": array_1024_ge,
            "yosys_ge_area_mm2": yosys_ge_area_mm2,
            "opensta_28nm_area_mm2": opensta_28nm_area_mm2,
            "projected_28nm_area_mm2": array_1024_area_mm2,
            "opensta_28nm_vcd_power_mw": opensta_28nm_vcd_power_mw,
            "projected_500mhz_power_mw": array_1024_power_mw,
        },
        "dual_rtl_combined_area_mm2": combined_rtl_area_mm2,
        "dual_rtl_combined_gates_ge": combined_rtl_ge,
        "evidence_note": (
            "Gate counts, DFF counts, cell breakdown, and ltp_gate_levels are exact Yosys 0.71 outputs on "
            "rtl/ra_prism_v5_ctrl.v and rtl/gdn_rankk_commit_v5.v; 64-slice 1,024-lane array, SRAM macro timing, "
            "and 28nm area/power are macro-level projections (not commercial PDK P&R sign-off)."
        ),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

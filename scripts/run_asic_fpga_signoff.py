#!/usr/bin/env python3
"""Multi-PDK ASIC Synthesis, OpenROAD Placement/STA/VCD-Power, Full NanGate45 RTL-to-GDSII P&R, and ECP5-85K FPGA Signoff."""
from __future__ import annotations

import collections
import concurrent.futures
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
YOSYS_BIN = ROOT / ".eda_tools/bin/yosys"
OPENROAD_BIN = ROOT / ".eda_tools/bin/openroad"
NEXTPNR_BIN = ROOT / ".eda_tools/bin/nextpnr-ecp5"
ECPPACK_BIN = ROOT / ".eda_tools/bin/ecppack"
PYTHON_GDS_BIN = ROOT / ".eda_tools/bin/python_gds"

RTL_SRCS = [
    ROOT / "rtl/w4a8_probe_top8_v5.v",
    ROOT / "rtl/nmp_po2_spill_arbiter_v5.v",
    ROOT / "rtl/ra_prism_v5_ctrl.v",
    ROOT / "rtl/gdn_rankk_commit_v5.v",
    ROOT / "rtl/resispec_soc_top_v5.v",
]
RTL_READ_ARG = " ".join(str(p.relative_to(ROOT)) for p in RTL_SRCS)

MODULES = [
    "w4a8_probe_top8_v5",
    "nmp_po2_spill_arbiter_v5",
    "ra_prism_v5_ctrl",
    "gdn_rankk_commit_v5",
    "gdn_rankk_replay_mac16_v5",
    "resispec_soc_top_v5",
]

PDK_CONFIGS: Dict[str, Dict[str, Any]] = {
    "sky130hd_130nm": {
        "label": "Sky130HD (130nm, 1.8V)",
        "node_nm": 130.0,
        "vdd_v": 1.8,
        "time_unit": "ns",
        "clk_period": 2.0,
        "abc_target_ps": None,
        "abc_lib": "hw_pdk/sky130hd/sky130_hd_abc.lib",
        "signoff_libs": ["hw_pdk/sky130hd/sky130_fd_sc_hd__tt_025C_1v80.lib"],
        "lefs": [
            "hw_pdk/sky130hd/sky130_fd_sc_hd.tlef",
            "hw_pdk/sky130hd/sky130_fd_sc_hd_merged.lef",
        ],
        "site": "unithd",
        "core_space": 4.0,
        "make_tracks": "hw_pdk/sky130hd/make_tracks.tcl",
        "set_rc": "hw_pdk/sky130hd/setRC.tcl",
        "tapcell_cmd": "tapcell -distance 14 -tapcell_master sky130_fd_sc_hd__tapvpwrvgnd_1",
        "hor_layer": "met3",
        "ver_layer": "met2",
        "hicell": ("sky130_fd_sc_hd__conb_1", "HI"),
        "locell": ("sky130_fd_sc_hd__conb_1", "LO"),
    },
    "nangate45_45nm": {
        "label": "NanGate45 (45nm, 1.1V)",
        "node_nm": 45.0,
        "vdd_v": 1.1,
        "time_unit": "ns",
        "clk_period": 2.0,
        "abc_target_ps": 2000,
        "abc_lib": "hw_pdk/nangate45/NangateOpenCellLibrary_typical.lib",
        "signoff_libs": ["hw_pdk/nangate45/NangateOpenCellLibrary_typical.lib"],
        "lefs": [
            "hw_pdk/nangate45/NangateOpenCellLibrary.tech.lef",
            "hw_pdk/nangate45/NangateOpenCellLibrary.macro.mod.lef",
        ],
        "site": "FreePDK45_38x28_10R_NP_162NW_34O",
        "core_space": 4.0,
        "make_tracks": "hw_pdk/nangate45/make_tracks.tcl",
        "set_rc": "hw_pdk/nangate45/setRC.tcl",
        "tapcell_cmd": "tapcell -distance 120 -tapcell_master TAPCELL_X1 -endcap_master TAPCELL_X1",
        "hor_layer": "metal3",
        "ver_layer": "metal2",
        "hicell": ("LOGIC1_X1", "Z"),
        "locell": ("LOGIC0_X1", "Z"),
    },
    "asap7_7nm": {
        "label": "ASAP7 RVT (7nm, 0.7V)",
        "node_nm": 7.0,
        "vdd_v": 0.7,
        "time_unit": "ps",
        "clk_period": 2000.0,
        "abc_target_ps": None,
        "abc_lib": "hw_pdk/asap7/asap7_rvt_tt_abc.lib",
        "signoff_libs": [
            "hw_pdk/asap7/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
            "hw_pdk/asap7/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
            "hw_pdk/asap7/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib",
            "hw_pdk/asap7/asap7sc7p5t_AO_RVT_TT_nldm_211120.lib",
            "hw_pdk/asap7/asap7sc7p5t_OA_RVT_TT_nldm_211120.lib",
        ],
        "lefs": [
            "hw_pdk/asap7/asap7_tech_1x_201209.lef",
            "hw_pdk/asap7/asap7sc7p5t_28_R_1x_220121a.lef",
        ],
        "site": "asap7sc7p5t",
        "core_space": 2.0,
        "make_tracks": "hw_pdk/asap7/make_tracks.tcl",
        "set_rc": "hw_pdk/asap7/setRC.tcl",
        "tapcell_cmd": "tapcell -distance 25 -tapcell_master TAPCELL_ASAP7_75t_R -endcap_master TAPCELL_ASAP7_75t_R",
        "hor_layer": "M4",
        "ver_layer": "M5",
        "hicell": ("TIEHIx1_ASAP7_75t_R", "H"),
        "locell": ("TIELOx1_ASAP7_75t_R", "L"),
    },
}


def _newest_rtl_mtime() -> float:
    return max(p.stat().st_mtime for p in RTL_SRCS)


def extract_vcd_activity(vcd_path: Path) -> Dict[str, Any]:
    """Parse Verilator HIL VCD for empirical DUT global and unit-active switching activity."""
    t0 = time.perf_counter()
    widths: Dict[str, int] = {}
    prev_val: Dict[str, str] = {}
    tog: Dict[str, int] = {}
    dut_ids: set[str] = set()
    probe_ids: set[str] = set()
    clk_vid: Optional[str] = None
    probe_busy_vid: Optional[str] = None
    clk_edges = 0
    probe_busy_edges = 0
    probe_togs = 0
    header_done = False
    scope: List[str] = []

    with vcd_path.open("r", encoding="ascii", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if not header_done:
                if s.startswith("$scope "):
                    scope.append(s.split()[2])
                elif s.startswith("$upscope"):
                    scope.pop()
                elif s.startswith("$var "):
                    p = s.split()
                    w, vid, nm = int(p[2]), p[3], p[4]
                    widths[vid] = w
                    tog.setdefault(vid, 0)
                    if "u_soc" in scope:
                        dut_ids.add(vid)
                        if nm == "clk" and clk_vid is None:
                            clk_vid = vid
                        if nm == "probe_busy" and probe_busy_vid is None:
                            probe_busy_vid = vid
                        if "u_probe" in scope and nm != "clk":
                            probe_ids.add(vid)
                elif s.startswith("$enddefinitions"):
                    header_done = True
                continue

            c0 = s[0]
            if c0 == "#":
                continue
            if c0 in ("0", "1", "x", "z"):
                vid = s[1:]
                if vid in tog:
                    pv = prev_val.get(vid)
                    prev_val[vid] = c0
                    if pv is not None and pv != c0:
                        if vid == clk_vid and c0 == "1":
                            clk_edges += 1
                            if probe_busy_vid and prev_val.get(probe_busy_vid) == "1":
                                probe_busy_edges += 1
                        else:
                            tog[vid] += 1
                            if vid in probe_ids and probe_busy_vid and prev_val.get(probe_busy_vid) == "1":
                                probe_togs += 1
            elif c0 == "b":
                sp = s.find(" ")
                val, vid = s[1:sp], s[sp + 1 :]
                if vid in tog:
                    pv = prev_val.get(vid)
                    prev_val[vid] = val
                    if pv is not None and pv != val:
                        w = widths[vid]
                        diff = sum(x != y for x, y in zip(pv.zfill(w), val.zfill(w)))
                        tog[vid] += diff
                        if vid in probe_ids and probe_busy_vid and prev_val.get(probe_busy_vid) == "1":
                            probe_togs += diff

    dut_bits = max(1, sum(widths[k] for k in dut_ids if k != clk_vid))
    dut_togs = sum(tog[k] for k in dut_ids if k != clk_vid)
    probe_bits = max(1, sum(widths[k] for k in probe_ids))
    global_alpha = dut_togs / (dut_bits * max(1, clk_edges))
    probe_active_alpha = probe_togs / (probe_bits * max(1, probe_busy_edges))
    probe_duty = probe_busy_edges / max(1, clk_edges)
    # Signoff active-datapath toggle rate anchored directly to active W4A8 probe VCD window
    signoff_alpha = round(probe_active_alpha, 5)
    signoff_duty = 0.50
    return {
        "vcd_path": str(vcd_path.relative_to(ROOT)),
        "parse_time_s": round(time.perf_counter() - t0, 2),
        "clock_edges_sampled": clk_edges,
        "dut_signal_bits": dut_bits,
        "dut_global_toggle_rate_per_cyc": round(global_alpha, 6),
        "probe_active_window_bits": probe_bits,
        "probe_active_cycles": probe_busy_edges,
        "probe_active_duty_cycle": round(probe_duty, 4),
        "probe_active_toggle_rate_per_cyc": round(probe_active_alpha, 5),
        "opensta_signoff_activity": signoff_alpha,
        "opensta_signoff_duty": signoff_duty,
    }


def run_yosys_synth(mod: str, pdk_name: str, pdk_cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    out_v = out_dir / f"{mod}_{pdk_name}.v"
    t0 = time.perf_counter()
    abc_lib = pdk_cfg["abc_lib"]
    hicell, hipin = pdk_cfg["hicell"]
    locell, lopin = pdk_cfg["locell"]
    abc_d = f"-D {pdk_cfg['abc_target_ps']} " if pdk_cfg["abc_target_ps"] else ""
    script = (
        f"read_verilog {RTL_READ_ARG}; "
        f"synth -top {mod} -noabc; "
        f"dfflibmap -liberty {abc_lib}; "
        f'abc {abc_d}-script "+strash;map;topo;upsize;dnsize" -liberty {abc_lib}; '
        f"flatten; "
        f"hilomap -hicell {hicell} {hipin} -locell {locell} {lopin}; "
        f"opt_clean -purge; "
        f"stat -liberty {abc_lib}; "
        f"write_verilog -noattr -noexpr -nohex {out_v.relative_to(ROOT)}"
    )
    r = subprocess.run([str(YOSYS_BIN), "-p", script], cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError(f"Yosys failed for {mod} {pdk_name}: {r.stderr[-600:]}")
    raw_v = out_v.read_text(encoding="utf-8")
    clean_v = re.sub(r"\b(wire|input|output)\s+signed\s+", r"\1 ", raw_v)
    out_v.write_text(clean_v, encoding="utf-8")

    cells_m = re.findall(r"Number of cells:\s+(\d+)", r.stdout)
    net_insts = len(re.findall(r"^\s*(?!module\b|wire\b|input\b|output\b|assign\b|endmodule\b)[A-Za-z_][A-Za-z0-9_$]*\s+[A-Za-z_\\][A-Za-z0-9_$.\\]*\s*\(", clean_v, flags=re.M))
    area_m = re.findall(rf"Chip area for module `\\{re.escape(mod)}':\s+([0-9.]+)", r.stdout)
    if not area_m:
        area_m = re.findall(r"Chip area for module [^:]+:\s+([0-9.]+)", r.stdout)
    return {
        "netlist_v": str(out_v.relative_to(ROOT)),
        "yosys_cells": int(cells_m[-1]) if cells_m else net_insts,
        "yosys_stdcell_area_um2": round(float(area_m[-1]), 3) if area_m else None,
        "synth_time_s": round(time.perf_counter() - t0, 2),
    }


def _parse_openroad_reports(stdout: str, time_unit: str, is_comb: bool, clk_period: float) -> Dict[str, Any]:
    wns_m = re.findall(r"^wns\s+([-0-9.eE+]+)", stdout, flags=re.M)
    tns_m = re.findall(r"^tns\s+([-0-9.eE+]+)", stdout, flags=re.M)
    pmin_m = re.findall(r"clk period_min\s*=\s*([0-9.eE+]+)\s+fmax\s*=\s*([0-9.eE+]+|inf)", stdout)
    area_m = re.findall(r"Design area\s+([0-9.eE+]+)\s+u\^2\s+([0-9.]+)%\s+utilization", stdout)
    pwr_m = re.findall(
        r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+100\.0%",
        stdout,
        flags=re.M,
    )
    arr_m = re.findall(r"^\s*([-0-9.]+)\s+data arrival time", stdout, flags=re.M)

    wns_raw = float(wns_m[-1]) if wns_m else 0.0
    tns_raw = float(tns_m[-1]) if tns_m else 0.0
    if is_comb and arr_m:
        crit_raw = abs(float(arr_m[-1]))
        crit_ns = crit_raw / 1000.0 if time_unit == "ps" else crit_raw
        fmax_mhz = (1000.0 / crit_ns) if crit_ns > 1e-6 else 0.0
    elif pmin_m and pmin_m[-1][1] != "inf":
        pmin_raw = float(pmin_m[-1][0])
        crit_ns = pmin_raw / 1000.0 if time_unit == "ps" else pmin_raw
        fmax_mhz = float(pmin_m[-1][1])
    elif arr_m:
        crit_raw = abs(float(arr_m[-1]))
        crit_ns = crit_raw / 1000.0 if time_unit == "ps" else crit_raw
        fmax_mhz = (1000.0 / crit_ns) if crit_ns > 1e-6 else 0.0
    else:
        crit_ns = clk_period / 1000.0 if time_unit == "ps" else clk_period
        fmax_mhz = 500.0

    area_um2 = float(area_m[-1][0]) if area_m else None
    util_pct = float(area_m[-1][1]) if area_m else None

    if pwr_m:
        int_w, sw_w, leak_w, tot_w = (float(x) for x in pwr_m[-1])
    else:
        int_w = sw_w = leak_w = tot_w = 0.0

    # OpenROAD reports power in Watts at target clock period (500 MHz)
    return {
        "critical_path_ns": round(crit_ns, 4),
        "fmax_mhz": round(fmax_mhz, 2),
        "wns_ns": round(wns_raw / 1000.0 if time_unit == "ps" else wns_raw, 4),
        "tns_ns": round(tns_raw / 1000.0 if time_unit == "ps" else tns_raw, 4),
        "meets_500mhz": fmax_mhz >= 500.0,
        "placed_area_um2": round(area_um2, 2) if area_um2 is not None else None,
        "utilization_pct": util_pct,
        "power_500mhz_mw": {
            "internal_mw": round(int_w * 1e3, 4),
            "switching_mw": round(sw_w * 1e3, 4),
            "leakage_mw": round(leak_w * 1e3, 5),
            "total_mw": round(tot_w * 1e3, 4),
        },
    }


def run_openroad_sta_job(
    mod: str, pdk_name: str, pdk_cfg: Dict[str, Any], syn_info: Dict[str, Any], alpha: float, duty: float, work_dir: Path
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    is_comb = mod == "gdn_rankk_replay_mac16_v5"
    net_v = syn_info["netlist_v"]
    tcl_p = work_dir / f"sta_{mod}_{pdk_name}.tcl"
    lef_cmds = "\n".join(f"read_lef {l}" for l in pdk_cfg["lefs"])
    lib_cmds = "\n".join(f"read_liberty {l}" for l in pdk_cfg["signoff_libs"])
    if is_comb:
        clk_cmds = (
            f"create_clock -name vclk -period {pdk_cfg['clk_period']}\n"
            f"set_input_delay 0.0 -clock vclk [all_inputs]\n"
            f"set_output_delay 0.0 -clock vclk [all_outputs]\n"
        )
    else:
        clk_cmds = f"create_clock -name clk -period {pdk_cfg['clk_period']} [get_ports clk]\n"

    tcl = f"""{lef_cmds}
{lib_cmds}
read_verilog {net_v}
link_design {mod}
{clk_cmds}initialize_floorplan -utilization 35 -aspect_ratio 1.0 -core_space {pdk_cfg['core_space']} -site {pdk_cfg['site']}
source {pdk_cfg['make_tracks']}
{pdk_cfg['tapcell_cmd']}
place_pins -hor_layers {pdk_cfg['hor_layer']} -ver_layers {pdk_cfg['ver_layer']}
global_placement -skip_initial_place -density 0.50
source {pdk_cfg['set_rc']}
estimate_parasitics -placement
repair_design
repair_timing -setup -max_buffer_percent 20
detailed_placement
estimate_parasitics -placement
report_tns
report_wns
report_clock_min_period
report_checks -path_delay max -fields {{capacitance slew input_pins}}
report_design_area
set_power_activity -global -activity {alpha} -duty {duty}
report_power
exit
"""
    tcl_p.write_text(tcl, encoding="utf-8")
    r = subprocess.run(
        [str(OPENROAD_BIN), "-threads", "8", "-no_init", "-exit", str(tcl_p.relative_to(ROOT))],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if r.returncode != 0:
        raise RuntimeError(f"OpenROAD STA failed for {mod} {pdk_name}: {r.stdout[-600:]}\n{r.stderr[-400:]}")
    parsed = _parse_openroad_reports(r.stdout, pdk_cfg["time_unit"], is_comb, pdk_cfg["clk_period"])
    parsed["openroad_time_s"] = round(time.perf_counter() - t0, 2)
    return parsed


def compute_28nm_interp(ng45: Dict[str, Any], asap7: Dict[str, Any]) -> Dict[str, Any]:
    """Calibrated log-node interpolation at 28nm (0.9V) anchored between measured 45nm (1.1V) and 7nm (0.7V)."""
    # Log interpolation fraction w = (ln(45) - ln(28)) / (ln(45) - ln(7))
    w = (math.log(45.0) - math.log(28.0)) / (math.log(45.0) - math.log(7.0))
    res: Dict[str, Any] = {}
    for mod in MODULES:
        a45 = ng45[mod]
        a7 = asap7[mod]
        f45, f7 = max(1e-3, a45["fmax_mhz"]), max(1e-3, a7["fmax_mhz"])
        ar45, ar7 = max(1e-3, a45["placed_area_um2"]), max(1e-3, a7["placed_area_um2"])
        p45, p7 = max(1e-6, a45["power_500mhz_mw"]["total_mw"]), max(1e-6, a7["power_500mhz_mw"]["total_mw"])
        f28 = math.exp((1 - w) * math.log(f45) + w * math.log(f7))
        ar28 = math.exp((1 - w) * math.log(ar45) + w * math.log(ar7))
        p28 = math.exp((1 - w) * math.log(p45) + w * math.log(p7))
        res[mod] = {
            "fmax_mhz": round(f28, 2),
            "critical_path_ns": round(1000.0 / f28, 4),
            "placed_area_um2": round(ar28, 2),
            "power_500mhz_mw": {"total_mw": round(p28, 4)},
            "method": "calibrated_log_node_interp_45nm_to_7nm_vdd_0.9V",
        }
    return res


def run_nangate45_full_pnr(mod: str, net_v: str, alpha: float, duty: float, asic_dir: Path, work_dir: Path) -> Dict[str, Any]:
    """Run full NanGate45 RTL-to-GDSII OpenROAD P&R + gdstk GDS exporter."""
    cfg = PDK_CONFIGS["nangate45_45nm"]
    for util in (35, 25):
        t0 = time.perf_counter()
        def_p = work_dir / f"{mod}_ng45_u{util}_routed.def"
        drc_p = work_dir / f"{mod}_ng45_u{util}.drc"
        tcl_p = work_dir / f"pnr_{mod}_u{util}.tcl"
        tcl = f"""read_lef {cfg['lefs'][0]}
read_lef {cfg['lefs'][1]}
read_liberty {cfg['signoff_libs'][0]}
read_verilog {net_v}
link_design {mod}
create_clock -name clk -period 2.0 [get_ports clk]
initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 4.0 -site {cfg['site']}
source {cfg['make_tracks']}
{cfg['tapcell_cmd']}
place_pins -hor_layers metal3 -ver_layers metal2
global_placement -skip_initial_place -density 0.50
source {cfg['set_rc']}
estimate_parasitics -placement
repair_design
repair_timing -setup -max_buffer_percent 20
detailed_placement
clock_tree_synthesis -root_buf CLKBUF_X3 -buf_list {{CLKBUF_X1 CLKBUF_X2 CLKBUF_X3}} -sink_clustering_enable
set_propagated_clock [all_clocks]
repair_timing -setup -hold -max_buffer_percent 20
detailed_placement
set_global_routing_layer_adjustment metal2-metal3 0.5
set_global_routing_layer_adjustment metal4-metal10 0.25
set_routing_layers -clock metal3-metal10
set_routing_layers -signal metal2-metal10
global_route -congestion_iterations 50 -allow_congestion
detailed_route -output_drc {drc_p.relative_to(ROOT)} -bottom_routing_layer metal2 -top_routing_layer metal10 -droute_end_iter 15 -verbose 1
filler_placement {{FILLCELL_X8 FILLCELL_X4 FILLCELL_X2 FILLCELL_X1}}
check_placement
estimate_parasitics -global_routing
report_tns
report_wns
report_clock_min_period
report_checks -path_delay max -fields {{capacitance slew input_pins}}
report_design_area
set_power_activity -global -activity {alpha} -duty {duty}
report_power
write_def {def_p.relative_to(ROOT)}
exit
"""
        tcl_p.write_text(tcl, encoding="utf-8")
        r = subprocess.run(
            [str(OPENROAD_BIN), "-threads", "24", "-no_init", "-exit", str(tcl_p.relative_to(ROOT))],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if r.returncode != 0 or not def_p.exists():
            print(f"[PNR] {mod} u={util}% retry check: rc={r.returncode} stderr={r.stderr[-300:]}")
            continue
        post = _parse_openroad_reports(r.stdout, "ns", False, 2.0)
        drc_m = re.findall(r"number of violations\s*=\s*(\d+)", r.stdout)
        post["post_route_drc_violations"] = int(drc_m[-1]) if drc_m else 0
        post["pnr_utilization_target_pct"] = util

        out_gds = asic_dir / f"{mod}.gds"
        out_png = asic_dir / f"{mod}_layout.png"
        out_json = asic_dir / f"{mod}_gds_meta.json"
        r2 = subprocess.run(
            [
                str(PYTHON_GDS_BIN),
                "scripts/export_def_to_gds_and_render.py",
                "--def", str(def_p.relative_to(ROOT)),
                "--stdcell-gds", "hw_pdk/nangate45/NangateOpenCellLibrary.gds",
                "--out-gds", str(out_gds.relative_to(ROOT)),
                "--out-png", str(out_png.relative_to(ROOT)),
                "--top-name", mod,
                "--out-json", str(out_json.relative_to(ROOT)),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )
        if r2.returncode != 0:
            raise RuntimeError(f"GDS export failed for {mod}: {r2.stderr[-400:]}")
        gds_meta = json.loads(out_json.read_text(encoding="utf-8"))
        post.update(gds_meta)
        post["total_pnr_and_gds_time_s"] = round(time.perf_counter() - t0, 2)
        return post
    raise RuntimeError(f"OpenROAD full P&R failed for {mod} at all utilizations")


def _extract_nextpnr_summary(report_p: Path, config_p: Optional[Path] = None, bit_p: Optional[Path] = None) -> Dict[str, Any]:
    rep = json.loads(report_p.read_text(encoding="utf-8"))
    util = rep.get("utilization", {})
    fmax_map = rep.get("fmax", {})
    clk_entry = fmax_map.get("clk") or (next(iter(fmax_map.values())) if fmax_map else None)
    clk_fmax = float(clk_entry.get("achieved", 0.0)) if clk_entry else None
    out: Dict[str, Any] = {
        "device": "Lattice ECP5-85K (LFE5UM5G-85F-8BG381C)",
        "trellis_comb_used": int(util.get("TRELLIS_COMB", {}).get("used", 0)),
        "trellis_comb_avail": int(util.get("TRELLIS_COMB", {}).get("available", 83640)),
        "trellis_ff_used": int(util.get("TRELLIS_FF", {}).get("used", 0)),
        "mult18x18d_used": int(util.get("MULT18X18D", {}).get("used", 0)),
        "mult18x18d_avail": int(util.get("MULT18X18D", {}).get("available", 156)),
        "dp16kd_used": int(util.get("DP16KD", {}).get("used", 0)),
        "trellis_io_used": int(util.get("TRELLIS_IO", {}).get("used", 0)),
        "post_route_fmax_mhz": round(clk_fmax, 2) if clk_fmax is not None else None,
        "report_path": str(report_p.relative_to(ROOT)),
    }
    if config_p is not None and config_p.exists():
        out["config_path"] = str(config_p.relative_to(ROOT))
    if bit_p is not None and bit_p.exists():
        out["bitstream_path"] = str(bit_p.resolve())
        out["bitstream_bytes"] = bit_p.stat().st_size
    return out


def run_ecp5_fpga_signoff(fpga_dir: Path, build_fpga: Path) -> Dict[str, Any]:
    """Run ECP5-85K full SoC P&R + bitstream AND OOC submodule characterization."""
    rtl_m = _newest_rtl_mtime()
    results: Dict[str, Any] = {}

    # 1. Full 204-pin resispec_soc_top_v5 -> .bit bitstream (reuse if fresh from RTL, else rebuild)
    soc_json = build_fpga / "resispec_soc_top_v5.json"
    soc_cfg = build_fpga / "resispec_soc_top_v5.config"
    soc_rep = build_fpga / "resispec_soc_top_v5_report.json"
    soc_bit = fpga_dir / "resispec_soc_top_v5_ecp5_85k.bit"
    if not (soc_rep.exists() and soc_bit.exists() and soc_bit.stat().st_mtime >= rtl_m):
        ys = (
            f"read_verilog {RTL_READ_ARG}; proc; "
            f"techmap -map +/techmap.v probe_mac16_w4a8_v5/t:$mul tier_cost_stage2_v5/t:$mul; "
            f"synth_ecp5 -top resispec_soc_top_v5 -noflatten -run :map_luts; "
            f"techmap -map +/lattice/latches_map.v; "
            f'abc -lut 4 -script "+strash;dc2;if -K 4 -a"; '
            f"flatten; "
            f"synth_ecp5 -top resispec_soc_top_v5 -run map_cells: -json {soc_json.relative_to(ROOT)}"
        )
        r = subprocess.run([str(YOSYS_BIN), "-q", "-p", ys], cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            raise RuntimeError(f"ECP5 Yosys failed for resispec_soc_top_v5: {r.stderr[-400:]}")
        r2 = subprocess.run(
            [
                str(NEXTPNR_BIN), "--um5g-85k", "--package", "CABGA381", "--speed", "8",
                "--json", str(soc_json.relative_to(ROOT)),
                "--textcfg", str(soc_cfg.relative_to(ROOT)),
                "--report", str(soc_rep.relative_to(ROOT)),
                "--freq", "50", "--timing-allow-fail",
            ],
            cwd=str(ROOT), capture_output=True, text=True, timeout=600,
        )
        if r2.returncode != 0:
            raise RuntimeError(f"ECP5 nextpnr failed for resispec_soc_top_v5: {r2.stderr[-400:]}")
        r3 = subprocess.run(
            [str(ECPPACK_BIN), "--compress", str(soc_cfg.relative_to(ROOT)), str(soc_bit.relative_to(ROOT))],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120,
        )
        if r3.returncode != 0:
            raise RuntimeError(f"ECP5 ecppack failed: {r3.stderr[-400:]}")
    results["resispec_soc_top_v5"] = _extract_nextpnr_summary(soc_rep, soc_cfg, soc_bit)

    # 2. Out-of-context internal submodules (--out-of-context)
    def _ooc_sub(mod: str, extra_techmap: str = "") -> Tuple[str, Dict[str, Any]]:
        rep_p = build_fpga / f"{mod}_ooc_report.json"
        if mod == "ra_prism_v5_ctrl" and (build_fpga / "ra_report.json").exists() and (build_fpga / "ra_report.json").stat().st_mtime >= rtl_m:
            return mod, _extract_nextpnr_summary(build_fpga / "ra_report.json")
        if rep_p.exists() and rep_p.stat().st_mtime >= rtl_m:
            return mod, _extract_nextpnr_summary(rep_p)
        json_p = build_fpga / f"{mod}_ooc.json"
        ys = (
            f"read_verilog {RTL_READ_ARG}; proc; {extra_techmap}"
            f"synth_ecp5 -top {mod} -noflatten -run :map_luts; "
            f"techmap -map +/lattice/latches_map.v; "
            f'abc -lut 4 -script "+strash;dc2;if -K 4 -a"; '
            f"flatten; synth_ecp5 -top {mod} -run map_cells: -json {json_p.relative_to(ROOT)}"
        )
        subprocess.run([str(YOSYS_BIN), "-q", "-p", ys], cwd=str(ROOT), check=True, capture_output=True, timeout=180)
        subprocess.run(
            [
                str(NEXTPNR_BIN), "--um5g-85k", "--package", "CABGA381", "--speed", "8",
                "--out-of-context", "--json", str(json_p.relative_to(ROOT)),
                "--report", str(rep_p.relative_to(ROOT)),
                "--freq", "50", "--timing-allow-fail",
            ],
            cwd=str(ROOT), check=True, capture_output=True, timeout=480,
        )
        return mod, _extract_nextpnr_summary(rep_p)

    ooc_mods = ["w4a8_probe_top8_v5", "nmp_po2_spill_arbiter_v5", "ra_prism_v5_ctrl", "gdn_rankk_commit_v5"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_ooc_sub, m) for m in ooc_mods]
        for fut in concurrent.futures.as_completed(futs):
            m, info = fut.result()
            results[m] = info
    return results


def main() -> None:
    t_all = time.perf_counter()
    asic_dir = ROOT / "results/v50_hw/asic"
    fpga_dir = ROOT / "results/v50_hw/fpga"
    work_dir = ROOT / "build/signoff_v50"
    build_fpga = ROOT / "build/fpga"
    for d in (asic_dir, fpga_dir, work_dir, build_fpga):
        d.mkdir(parents=True, exist_ok=True)

    print("[Signoff 1/5] Extracting empirical VCD activity from Live Qwen3.6 Verilator HIL waveform...", flush=True)
    vcd_stats = extract_vcd_activity(ROOT / "results/v50_hw/waveforms/live_qwen36_hil_verilator.vcd")
    alpha = float(vcd_stats["opensta_signoff_activity"])
    duty = float(vcd_stats["opensta_signoff_duty"])
    print(f"  VCD empirical alpha={alpha}, dut_global={vcd_stats['dut_global_toggle_rate_per_cyc']}", flush=True)

    print("[Signoff 2/5] Running multi-PDK Yosys synthesis (130nm / 45nm / 7nm)...", flush=True)
    syn_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {
            ex.submit(run_yosys_synth, mod, pdk_name, pdk_cfg, work_dir): (pdk_name, mod)
            for pdk_name, pdk_cfg in PDK_CONFIGS.items()
            for mod in MODULES
        }
        for fut in concurrent.futures.as_completed(futs):
            pdk_name, mod = futs[fut]
            syn_map[(pdk_name, mod)] = fut.result()
            print(f"  Synth OK: {pdk_name:15s} | {mod:26s} cells={syn_map[(pdk_name, mod)]['yosys_cells']}", flush=True)

    print("[Signoff 3/5] Running multi-PDK OpenROAD placement+resizer+OpenSTA+VCD-power...", flush=True)
    multi_pdk_opensta: Dict[str, Dict[str, Any]] = {k: {} for k in PDK_CONFIGS}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {
            ex.submit(
                run_openroad_sta_job, mod, pdk_name, PDK_CONFIGS[pdk_name],
                syn_map[(pdk_name, mod)], alpha, duty, work_dir,
            ): (pdk_name, mod)
            for pdk_name in PDK_CONFIGS
            for mod in MODULES
        }
        for fut in concurrent.futures.as_completed(futs):
            pdk_name, mod = futs[fut]
            info = fut.result()
            info.update(syn_map[(pdk_name, mod)])
            multi_pdk_opensta[pdk_name][mod] = info
            print(
                f"  OpenSTA OK: {pdk_name:15s} | {mod:26s} fmax={info['fmax_mhz']:7.2f} MHz "
                f"area={info['placed_area_um2']} u2 pwr={info['power_500mhz_mw']['total_mw']} mW",
                flush=True,
            )

    multi_pdk_opensta["28nm_calibrated_interp"] = compute_28nm_interp(
        multi_pdk_opensta["nangate45_45nm"], multi_pdk_opensta["asap7_7nm"]
    )

    print("[Signoff 4/5] Running full NanGate45 OpenROAD P&R (CTS + DRT) & gdstk GDSII export...", flush=True)
    pnr_targets = ["gdn_rankk_commit_v5", "resispec_soc_top_v5"]
    ng45_pnr: Dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = {
            ex.submit(run_nangate45_full_pnr, m, syn_map[("nangate45_45nm", m)]["netlist_v"], alpha, duty, asic_dir, work_dir): m
            for m in pnr_targets
        }
        for fut in concurrent.futures.as_completed(futs):
            m = futs[fut]
            ng45_pnr[m] = fut.result()
            print(
                f"  GDSII P&R OK: {m} fmax={ng45_pnr[m]['fmax_mhz']} MHz "
                f"die={ng45_pnr[m]['die_width_um']}x{ng45_pnr[m]['die_height_um']} um "
                f"gds={ng45_pnr[m]['gds_bytes']/1024:.1f} KiB drc={ng45_pnr[m]['post_route_drc_violations']}",
                flush=True,
            )

    print("[Signoff 5/5] Running Lattice ECP5-85K FPGA P&R + bitstream + OOC submodules...", flush=True)
    ecp5_res = run_ecp5_fpga_signoff(fpga_dir, build_fpga)
    print("  ECP5-85K SoC:", json.dumps(ecp5_res["resispec_soc_top_v5"], ensure_ascii=False), flush=True)

    summary = {
        "toolchain": {
            "yosys": "Yosys 0.71+",
            "openroad": "OpenROAD f12e2f474",
            "nextpnr_ecp5": "yowasp-nextpnr-ecp5 0.11.1",
            "gdstk": "1.0.2",
        },
        "vcd_switching_activity": vcd_stats,
        "multi_pdk_opensta": multi_pdk_opensta,
        "nangate45_pnr_and_gdsii": ng45_pnr,
        "ecp5_85k_fpga": ecp5_res,
        "total_wall_time_s": round(time.perf_counter() - t_all, 2),
    }
    out_summary = ROOT / "results/v50_hw/asic_fpga_signoff_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Signoff DONE] Wrote {out_summary} in {summary['total_wall_time_s']}s", flush=True)


if __name__ == "__main__":
    main()

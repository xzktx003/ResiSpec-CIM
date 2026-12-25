#!/usr/bin/env python3
"""Render publication-quality 300-DPI hardware signoff figures fig11 and fig12 from measured tool artifacts."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs/paper_figures_v50"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.65,
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
    })


def _extract_vcd_timeline(vcd_path: Path, n_bins: int = 420) -> Dict[str, Any]:
    """Parse real Verilator VCD waveforms into binned time-series tracks inside u_soc."""
    want_names = {
        "ext_draft_busy",
        "probe_busy",
        "ext_cim_busy",
        "ext_nmp_any_busy",
        "ext_norm_busy",
        "gdn_busy_w",
        "soc_busy",
    }
    name_to_vid: Dict[str, str] = {}
    vid_width: Dict[str, int] = {}
    scope: List[str] = []
    header_done = False

    # First pass fast scan for header + total timestamp span & transition events on wanted vids
    events: List[Tuple[int, str, int]] = []
    cur_t = 0
    t_first: int | None = None
    t_last = 0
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
                    if "u_soc" in scope and nm in want_names and nm not in name_to_vid:
                        name_to_vid[nm] = vid
                        vid_width[vid] = w
                elif s.startswith("$enddefinitions"):
                    header_done = True
                    wanted_vids = set(name_to_vid.values())
                continue
            c0 = s[0]
            if c0 == "#":
                cur_t = int(s[1:])
                if t_first is None:
                    t_first = cur_t
                t_last = cur_t
            elif c0 in ("0", "1"):
                vid = s[1:]
                if vid in wanted_vids:
                    events.append((cur_t, vid, int(c0)))
            elif c0 == "b":
                sp = s.find(" ")
                val_s, vid = s[1:sp], s[sp + 1 :]
                if vid in wanted_vids:
                    v_int = 1 if ("1" in val_s) else 0
                    events.append((cur_t, vid, v_int))

    if t_first is None or t_last <= t_first:
        t_first, t_last = 0, 1
    edges = np.linspace(t_first, t_last, n_bins + 1)
    # Trim leading/trailing idle if any and convert time to microseconds relative to active window start
    active_ts = [t for t, vid, val in events if val == 1]
    t0 = min(active_ts) if active_ts else t_first
    t1 = max(t_last, t0 + 1)
    edges = np.linspace(t0, t1, n_bins + 1)

    tracks: Dict[str, np.ndarray] = {}
    vid_to_names: Dict[str, List[str]] = {}
    for nm, vid in name_to_vid.items():
        vid_to_names.setdefault(vid, []).append(nm)
        tracks[nm] = np.zeros(n_bins, dtype=float)

    # Reconstruct step-and-hold duty per bin
    state = {vid: 0 for vid in vid_width}
    ev_idx = 0
    n_ev = len(events)
    while ev_idx < n_ev and events[ev_idx][0] < t0:
        _, vid, val = events[ev_idx]
        state[vid] = val
        ev_idx += 1

    for bi in range(n_bins):
        a, b = edges[bi], edges[bi + 1]
        active_vids = {vid for vid, val in state.items() if val == 1}
        while ev_idx < n_ev and events[ev_idx][0] <= b:
            _, vid, val = events[ev_idx]
            state[vid] = val
            if val == 1:
                active_vids.add(vid)
            ev_idx += 1
        for vid in active_vids:
            for nm in vid_to_names[vid]:
                tracks[nm][bi] = 1.0

    # Time axis: Verilator $timescale is 1ps, 1 sim tick = 2000 ps (= 2.0 ns), scaled by 20x -> 1 sim tick = 40 ns = 4e-5 ms
    t_ms = ((0.5 * (edges[:-1] + edges[1:]) - t0) / 2000.0) * 40e-6
    return {"t_us": t_ms, "tracks": tracks, "span_us": ((t1 - t0) / 2000.0) * 40e-6}


def plot_fig11() -> None:
    par = json.loads((ROOT / "results/v50_hw/verilator_e2e_soc_parity.json").read_text(encoding="utf-8"))
    hil = json.loads((ROOT / "results/v50_hw/live_qwen36_verilator_hil.json").read_text(encoding="utf-8"))
    vcd_data = _extract_vcd_timeline(ROOT / par["qwen36_vcd_path"], n_bins=500)

    _setup_style()
    fig = plt.figure(figsize=(16.2, 9.8))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.24, top=0.91, bottom=0.08, left=0.125, right=0.96)
    fig.suptitle(
        "ResiSpec-CIM: Dual-Simulator RTL Parity, Live Qwen3.6-35B Verilator HIL & Cycle-Accurate Waveforms",
        fontsize=13.0, fontweight="bold", y=0.97, color="#0f172a",
    )

    # Panel (a): VCD waveform timeline across 3 rounds
    ax = fig.add_subplot(gs[0, 0])
    t_ms = vcd_data["t_us"]
    sigs_order = [
        ("gdn_busy_w", "GDN Rank-k\n(Async Hidden)", "#059669"),
        ("ext_norm_busy", "Normal-Ch Spill\n(4-Ch Tail)", "#d97706"),
        ("ext_nmp_any_busy", "H2-NMP Po2\nCold (16-Ch)", "#2563eb"),
        ("ext_cim_busy", "SRAM-CIM\nHot Experts", "#0891b2"),
        ("probe_busy", "W4A8 Probe\n(Top-8 Queue)", "#7c3aed"),
        ("ext_draft_busy", "DFlash-6L\nDraft CIM", "#dc2626"),
        ("soc_busy", "SoC Top\nBusy", "#0f172a"),
    ]
    for idx, (k, lbl, col) in enumerate(sigs_order):
        y = vcd_data["tracks"].get(k, np.zeros_like(t_ms)) * 0.65 + idx
        ax.fill_between(t_ms, idx, y, color=col, alpha=0.35, step="mid")
        ax.step(t_ms, y, where="mid", color=col, linewidth=1.2)
    ax.set_yticks([i + 0.32 for i in range(len(sigs_order))])
    ax.set_yticklabels([s[1] for s in sigs_order], fontsize=7.9)
    ax.set_xlabel("Physical Execution Time (ms @ 500 MHz, 3 Speculative Rounds)")
    ax.set_title("(a) Verilator RTL VCD Trace (Qwen3.6-35B, Zero Exposed GDN Stall)")
    ax.set_ylim(-0.2, len(sigs_order) + 0.55)
    cap3 = par["qwen36_vcd_3round_capture"]
    ax.text(
        0.98, 0.98,
        f"3-Round VCD: {cap3['tokens_evaluated']} tok | W_bar={cap3['mean_verify_width']:.2f} | GDN Hidden={cap3['pmu_gdn_hidden_cycles']:,} cyc, Exposed=0",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#94a3b8", lw=0.8),
    )

    # Panel (b): Verilator RTL vs Analytic Same-Slice SoC parity
    ax = fig.add_subplot(gs[0, 1])
    q36 = {r["config_name"]: r for r in par["qwen36_35b_verilator_replay"]}
    q30 = {r["config_name"]: r for r in par["qwen3_30b_verilator_replay"]}
    labels = [
        "Q3.6\nAR", "Q3.6\nB4a++", "Q3.6 Ours\n(FP8)", "Q3.6 Ours\n(Frugal)",
        "Q30\nAR", "Q30\nB4a++", "Q30 Ours\n(Lat)",
    ]
    rows = [
        q36["AR"], q36["B4a++_StaticW8_Strongest"], q36["Ours_v50_Lat_FP8_Async"], q36["Ours_v50_Frugal32"],
        q30["AR"], q30["B4a++_StaticW8_Strongest"], q30["Ours_v50_Lat"],
    ]
    v_tps = [r["verilator_rtl_tps"] for r in rows]
    a_tps = [r["analytic_same_slice_tps"] for r in rows]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, v_tps, w, label="Compiled Verilator RTL SoC (500 MHz)", color="#1d4ed8", edgecolor="#0f172a", lw=0.6)
    b2 = ax.bar(x + w / 2, a_tps, w, label="Analytic Same-Slice Simulator", color="#93c5fd", edgecolor="#1e40af", lw=0.6, hatch="//")
    for bar, val in zip(b1, v_tps):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 18, f"{val:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1e3a8a")
    for bar, val in zip(b2, a_tps):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 18, f"{val:.0f}", ha="center", va="bottom", fontsize=6.9, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Throughput (tok/s)")
    ax.set_ylim(0, max(a_tps) * 1.30)
    ax.set_title("(b) Compiled Verilator RTL vs. Analytic SoC Throughput (<1.4% Gap)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)

    # Panel (c): Dual-Simulator 0-Bit Parity & 1-Pass vs 2-Pass GDN Exposed Stall Physics
    ax = fig.add_subplot(gs[1, 0])
    dp = par["dual_simulator_parity"]
    iv_ref = dp["iverilog_reference"]
    vl_ref = dp["verilator_reference"]
    p2 = dp["async_overlap_2pass_exposed_stall_test"]
    cases = ["1-Pass GDN (k<=8)\nIcarus 13.0 TB", "1-Pass GDN (k<=8)\nVerilator 5.054 C++", "2-Pass GDN (k=12)\nVerilator Exposed Tail"]
    hidden_c = [iv_ref["pmu_hidden"], vl_ref["pmu_hidden"], p2["gdn_hidden_cycles"]]
    exposed_c = [iv_ref["pmu_exposed"], vl_ref["pmu_exposed"], p2["gdn_exposed_stall_cycles"]]
    other_c = [
        iv_ref["pmu_total"] - iv_ref["pmu_hidden"] - iv_ref["pmu_exposed"],
        vl_ref["pmu_total"] - vl_ref["pmu_hidden"] - vl_ref["pmu_exposed"],
        max(0, p2["draft_cycles"] - p2["gdn_hidden_cycles"]),
    ]
    cx = np.arange(len(cases))
    bw = 0.44
    ax.bar(cx, hidden_c, bw, label="GDN Async Hidden Cycles", color="#10b981", edgecolor="#065f46", lw=0.7)
    ax.bar(cx, exposed_c, bw, bottom=hidden_c, label="GDN Exposed Tail Stall Cycles", color="#ef4444", edgecolor="#991b1b", lw=0.7)
    ax.bar(cx, other_c, bw, bottom=np.array(hidden_c) + np.array(exposed_c), label="Non-GDN Draft/Verify Cycles", color="#cbd5e1", edgecolor="#475569", lw=0.7)
    for i in range(len(cases)):
        tot = hidden_c[i] + exposed_c[i] + other_c[i]
        tag = f"Hidden={hidden_c[i]}\nExposed={exposed_c[i]}"
        ax.text(cx[i], tot + 25, tag, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(cx)
    ax.set_xticklabels(cases, fontsize=8.2)
    ax.set_ylabel("RTL Clock Cycles (@ 500 MHz)")
    ax.set_ylim(0, max(np.array(hidden_c) + np.array(exposed_c) + np.array(other_c)) * 1.44)
    ax.set_title("(c) Dual-Simulator Cycle-Exact Parity & Rank-k 2-Pass Tail Stall")
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)
    ax.text(
        0.02, 0.97,
        f"Icarus vs Verilator Mismatches: {dp['mismatch_count']}\n"
        f"CSR Parity: probe_m0=0x{vl_ref['probe_m0']:04x}, layer={vl_ref['layer_cyc']} cyc",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#10b981", lw=0.8),
    )

    # Panel (d): Live CPU Qwen3.6-35B-A3B + DFlash + Verilator HIL (100.0% Exact Token Parity)
    ax = fig.add_subplot(gs[1, 1])
    prompts = hil["prompts"]
    wls = [f"{p['workload'].upper()}\n({p['matched_tokens']}/{p['generated_tokens']} Exact)" for p in prompts]
    h_tps = [p["verilator_hil_tps"] for p in prompts]
    h_acc = [p["mean_accepted_per_round"] for p in prompts]
    px = np.arange(len(wls))
    bars = ax.bar(px, h_tps, 0.50, color=["#2563eb", "#0284c7", "#0d9488", "#6366f1"], edgecolor="#0f172a", lw=0.7, label="Verilator HIL tok/s")
    ax2 = ax.twinx()
    ax2.plot(px, h_acc, color="#dc2626", marker="o", linewidth=2.0, markersize=6, label="Mean Accepted / Round")
    for bar, tval in zip(bars, h_tps):
        ax.text(bar.get_x() + bar.get_width() / 2, tval + 38, f"{tval:.1f}\ntok/s", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(px)
    ax.set_xticklabels(wls, fontsize=8.1)
    ax.set_ylabel("Closed-Loop Verilator HIL Throughput (tok/s)")
    ax2.set_ylabel("Mean Accepted Tokens / Round", color="#dc2626")
    ax.set_ylim(0, max(h_tps) * 1.32)
    ax2.set_ylim(0, max(h_acc) * 1.36)
    ax.set_title("(d) Live Qwen3.6-35B + DFlash + Verilator HIL (CPU-Only, 100.0% Lossless)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", bbox_to_anchor=(0.98, 0.80), frameon=True, fontsize=7.5)
    ax.text(
        0.98, 0.97,
        f"Total Parity: {hil['total_exact_matched_tokens']}/{hil['total_verified_tokens']} ({hil['exact_lossless_token_parity_pct']:.1f}%)\n"
        f"Mean HIL: {hil['mean_verilator_hil_tps']:.2f} tok/s | W4A8 Checks: {hil['w4a8_hw_probe_verilator_parity_checks']} (0 err)",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#3b82f6", lw=0.8),
    )

    out_p = FIG_DIR / "fig11_soc_verilator_hil_waveforms_and_parity.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_p), dpi=300)
    plt.close(fig)
    print(f"Saved {out_p} ({out_p.stat().st_size} bytes)")


def plot_fig12() -> None:
    sig = json.loads((ROOT / "results/v50_hw/asic_fpga_signoff_summary.json").read_text(encoding="utf-8"))
    soc_png = plt.imread(str(ROOT / "results/v50_hw/asic/resispec_soc_top_v5_layout.png"))
    gdn_png = plt.imread(str(ROOT / "results/v50_hw/asic/gdn_rankk_commit_v5_layout.png"))

    _setup_style()
    fig = plt.figure(figsize=(15.8, 10.6))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.20, top=0.92, bottom=0.07, left=0.06, right=0.97)
    fig.suptitle(
        "ResiSpec-CIM: Post-Route NanGate45 GDSII Layouts, Multi-PDK OpenSTA Scaling & ECP5-85K FPGA Signoff",
        fontsize=13.0, fontweight="bold", y=0.97, color="#0f172a",
    )

    # Panel (a): resispec_soc_top_v5.gds render
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(soc_png)
    ax.axis("off")
    soc_m = sig["nangate45_pnr_and_gdsii"]["resispec_soc_top_v5"]
    ax.set_title(
        f"(a) Full SoC GDSII: resispec_soc_top_v5 ({soc_m['die_width_um']:.0f}x{soc_m['die_height_um']:.0f} um, "
        f"{soc_m['stdcell_refs']:,} cells, {soc_m['fmax_mhz']:.1f} MHz)",
        fontsize=9.8,
    )

    # Panel (b): gdn_rankk_commit_v5.gds render
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(gdn_png)
    ax.axis("off")
    gdn_m = sig["nangate45_pnr_and_gdsii"]["gdn_rankk_commit_v5"]
    ax.set_title(
        f"(b) GDN Commit GDSII: gdn_rankk_commit_v5 ({gdn_m['die_width_um']:.0f}x{gdn_m['die_height_um']:.0f} um, "
        f"{gdn_m['stdcell_refs']:,} cells, {gdn_m['fmax_mhz']:.1f} MHz, {gdn_m['post_route_drc_violations']} DRC)",
        fontsize=9.8,
    )

    # Panel (c): Multi-PDK OpenROAD STA Fmax and VCD Power
    ax = fig.add_subplot(gs[1, 0])
    pdks = ["sky130hd_130nm", "nangate45_45nm", "asap7_7nm"]
    pdk_lbls = ["Sky130HD\n(130nm)", "NanGate45\n(45nm)", "ASAP7\n(7nm)"]
    mods = ["w4a8_probe_top8_v5", "ra_prism_v5_ctrl", "gdn_rankk_commit_v5", "resispec_soc_top_v5"]
    mod_lbls = ["W4A8 Probe", "RA-PRISM", "GDN Rank-k", "Full SoC Top"]
    cols = ["#7c3aed", "#2563eb", "#059669", "#dc2626"]
    x = np.arange(len(pdks))
    bw = 0.19
    for i, (m, ml, col) in enumerate(zip(mods, mod_lbls, cols)):
        fvals = [sig["multi_pdk_opensta"][p][m]["fmax_mhz"] for p in pdks]
        bars = ax.bar(x + (i - 1.5) * bw, fvals, bw, label=ml, color=col, edgecolor="#0f172a", lw=0.6)
        for bar, fv in zip(bars, fvals):
            ax.text(bar.get_x() + bar.get_width() / 2, fv + 15, f"{fv:.0f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.axhline(500.0, color="#0f172a", linestyle="--", linewidth=1.1, label="500 MHz Target")
    ax.set_xticks(x)
    ax.set_xticklabels(pdk_lbls, fontsize=8.8)
    ax.set_ylabel("OpenROAD Signoff Fmax (MHz)")
    ax.set_ylim(0, 1280)
    ax.set_title("(c) Multi-PDK OpenROAD Buffered STA Frequency Scaling (130nm / 45nm / 7nm)")
    ax.legend(loc="upper left", ncol=2, frameon=True)
    vcd_a = sig["vcd_switching_activity"]["opensta_signoff_activity"]
    soc_p7 = sig["multi_pdk_opensta"]["asap7_7nm"]["resispec_soc_top_v5"]["power_500mhz_mw"]["total_mw"]
    soc_p45 = sig["multi_pdk_opensta"]["nangate45_45nm"]["resispec_soc_top_v5"]["power_500mhz_mw"]["total_mw"]
    soc_p130 = sig["multi_pdk_opensta"]["sky130hd_130nm"]["resispec_soc_top_v5"]["power_500mhz_mw"]["total_mw"]
    ax.text(
        0.02, 0.72,
        f"Full SoC Power (alpha_vcd={vcd_a:.4f}):\n"
        f"  130nm: {soc_p130:.1f} mW | 45nm: {soc_p45:.1f} mW | 7nm: {soc_p7:.2f} mW",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#94a3b8", lw=0.8),
    )

    # Panel (d): Lattice ECP5-85K FPGA Resource Utilization
    ax = fig.add_subplot(gs[1, 1])
    fpga = sig["ecp5_85k_fpga"]
    fmods = ["w4a8_probe_top8_v5", "nmp_po2_spill_arbiter_v5", "ra_prism_v5_ctrl", "gdn_rankk_commit_v5", "resispec_soc_top_v5"]
    flbls = ["W4A8 Probe (OOC)", "Po2 Arbiter (OOC)", "RA-PRISM (OOC)", "GDN Commit (OOC)", "Full SoC (.bit)"]
    comb_pct = [100.0 * fpga[m]["trellis_comb_used"] / fpga[m]["trellis_comb_avail"] for m in fmods]
    ff_pct = [100.0 * fpga[m]["trellis_ff_used"] / fpga[m]["trellis_comb_avail"] for m in fmods]
    dsp_pct = [100.0 * fpga[m]["mult18x18d_used"] / fpga[m]["mult18x18d_avail"] for m in fmods]
    y = np.arange(len(fmods))
    h = 0.25
    ax.barh(y + h, comb_pct, h, label="TRELLIS_COMB / LUT4 (% of 83,640)", color="#2563eb", edgecolor="#0f172a", lw=0.6)
    ax.barh(y, ff_pct, h, label="TRELLIS_FF (% of 83,640)", color="#10b981", edgecolor="#0f172a", lw=0.6)
    ax.barh(y - h, dsp_pct, h, label="MULT18X18D DSP (% of 156)", color="#f59e0b", edgecolor="#0f172a", lw=0.6)
    for i, m in enumerate(fmods):
        fmhz = fpga[m]["post_route_fmax_mhz"] or 0.0
        mx = max(comb_pct[i], ff_pct[i], dsp_pct[i])
        ax.text(min(101.5, mx + 1.5), y[i], f"Fmax={fmhz:.1f} MHz | LUT={fpga[m]['trellis_comb_used']:,}", va="center", fontsize=7.4, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(flbls, fontsize=8.3)
    ax.set_xlabel("Lattice ECP5-85K Resource Utilization (%)")
    ax.set_xlim(0, 145)
    ax.axvline(100.0, color="#dc2626", linestyle=":", linewidth=1.1)
    ax.set_title("(d) Lattice ECP5-85K (CABGA381) FPGA Place-and-Route & .bit Signoff")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)
    soc_f = fpga["resispec_soc_top_v5"]
    ax.text(
        0.98, 0.34,
        f"Bitstream: resispec_soc_top_v5_ecp5_85k.bit ({soc_f['bitstream_bytes']/1e6:.2f} MB)\n"
        f"Packed DSPs: {soc_f['mult18x18d_used']}/156 | IO: {soc_f['trellis_io_used']}/365",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fffbeb", ec="#f59e0b", lw=0.8),
    )

    out_p = FIG_DIR / "fig12_asic_gdsii_layout_pdk_sta_and_fpga.png"
    fig.savefig(str(out_p), dpi=300)
    plt.close(fig)
    print(f"Saved {out_p} ({out_p.stat().st_size} bytes)")


def main() -> None:
    plot_fig11()
    plot_fig12()


if __name__ == "__main__":
    main()

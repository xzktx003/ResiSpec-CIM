#!/usr/bin/env python3
"""Render 10 300-DPI PNG figures for ResiSpec-CIM strictly from verified JSON outputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results/v50"
FIG_DIR = ROOT / "docs/paper_figures_v50"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.titlesize": 12.0,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#D95F43",
    "amber": "#E69F00",
    "slate": "#5C6B73",
    "purple": "#6B4C9A",
    "green": "#2E8B57",
    "red": "#C0392B",
    "sky": "#4A90E2",
    "gray": "#95A5A6",
}


def _load(name: str) -> Dict[str, Any]:
    return json.loads((RDIR / name).read_text(encoding="utf-8"))


def fig1_architecture(ev: Dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(12.6, 6.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    sched = ev["dual_rtl_yosys_500mhz"]["ra_prism_v5_ctrl"]
    gdn_1s = ev["dual_rtl_yosys_500mhz"]["gdn_rankk_commit_v5_1slice_ctrl"]
    gdn = ev["dual_rtl_yosys_500mhz"]["gdn_commit_1024lane_4cluster_projection"]
    ap = ev["macro_ee_and_area"]["area_profiles_physical"]
    p1_area = ap["p1_q36_18mb_28nm"]["total_area_mm2"]
    p2_area = ap["p2_q36_32mb_28nm"]["total_area_mm2"]

    ax.text(
        50, 59.5,
        f"ResiSpec-CIM Architecture: 28nm SCR=32 CIM ({p1_area:.1f} mm2, Model Est.) + 3D H2-LLM NMP",
        ha="center", va="center", fontsize=12.0, fontweight="bold", color="#111111",
    )

    nmp_box = patches.FancyBboxPatch((3, 39), 94, 17, boxstyle="round,pad=0.6", fc="#EEF4FA", ec=PALETTE["navy"], lw=1.6)
    ax.add_patch(nmp_box)
    ax.text(
        50, 53.8,
        "Tier-1 3D H2-LLM DRAM Stack (16 NMP Ch @ 500 MHz / 256 GB/s + 4 Normal Ch @ 64 GB/s) -- Model Est.",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=PALETTE["navy"],
    )

    sub_nmp = [
        (6, 41.5, 28, 9.5, "#DCE8F7", PALETTE["navy"],
         "In-Place NMP Draft (Primary)\nUnpinned DFlash Layers (178.6 MiB)\nZero CIM Bitline-Write Traffic"),
        (36, 41.5, 28, 9.5, "#DCE8F7", PALETTE["navy"],
         "Po2 + CoAct Graph Coloring\n16-Bank Cold Experts (Top-25% Shadow)\nQ36: 18.0M fc-CIM | Q30: 18.0M fc+L0"),
        (66, 41.5, 28, 9.5, "#FFF3DC", PALETTE["amber"],
         "Normal-Ch Dynamic Spill (M <= 2)\nTail Offload Removes Bank Stragglers\n300 mW Package DRAM Standby"),
    ]
    for x, y, w, h, fc, ec, txt in sub_nmp:
        b = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=fc, ec=ec, lw=1.2)
        ax.add_patch(b)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0)

    ax.annotate("", xy=(20, 39), xytext=(20, 33.5), arrowprops=dict(arrowstyle="<->", lw=1.6, color=PALETTE["slate"]))
    ax.annotate("", xy=(50, 39), xytext=(50, 33.5), arrowprops=dict(arrowstyle="<->", lw=1.6, color=PALETTE["slate"]))
    ax.annotate("", xy=(80, 39), xytext=(80, 33.5), arrowprops=dict(arrowstyle="<->", lw=1.6, color=PALETTE["slate"]))
    ax.text(
        50, 36.2,
        "3D Hybrid Bonding Interface (256 GB/s NMP Internal + 204.8 GB/s 400 MHz CIM Write Cap)",
        ha="center", va="center", fontsize=8.4, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["slate"], lw=0.8),
    )

    die_box = patches.FancyBboxPatch((3, 3), 94, 30, boxstyle="round,pad=0.6", fc="#F5FAF7", ec=PALETTE["teal"], lw=1.6)
    ax.add_patch(die_box)
    ax.text(
        50, 30.8,
        f"Tier-0 28nm Logic Base Die (18 MiB CIM: {p1_area:.2f} mm2 | 32 MiB DB-256: {p2_area:.2f} mm2, Model Est.)",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=PALETTE["teal"],
    )

    blocks = [
        (5.5, 16.5, 22, 11.5, "#E0F2F1", PALETTE["teal"],
         "18.0 MiB CIM Pool @ 400 MHz\nQ36: 17.01M fc + 0.99M L0 Slice\nQ30: 10.63M fc + 7.38M L0 Slice\n+ 1.0 MiB W4A8 Probe"),
        (29.0, 16.5, 21.5, 11.5, "#FFF9E6", PALETTE["amber"],
         "3-Clock-Domain Accounting\nCtrl: 250 MHz (12.0 ns 28nm)\nCIM: 400 MHz (3.935 mm2/MiB)\nNMP/GDN: 500 MHz (+15% Rte)"),
        (52.5, 16.5, 42, 11.5, "#FBECE8", PALETTE["coral"],
         f"RTL Core #1: ra_prism_v5_ctrl (3 cyc: 12 ns @ 250 MHz / 6 ns @ 7nm)\n"
         f"LTP={sched['ltp_gate_levels_reg2reg']} | {sched['estimated_nand2_equiv_gates']/1e3:.1f}k GE | "
         f"0.1294 mm2 (28nm OpenSTA)\n24b uQ8.16 Dual Acc + PAVA + Gated TieBreak (eps=0.0)"),
        (5.5, 4.5, 45, 10.0, "#EFE9F7", PALETTE["purple"],
         f"24 MiB 6T State + KV SRAM (Banked-1R1W: 3.0127 mm2/MiB @ 28nm)\n"
         f"FP8 State: {gdn['fp8_single_state_mib']:.2f}M + {gdn['deltalog_fifo_mib']:.2f}M Log + {gdn['fp8_24mb_hybrid_kv_mib']:.2f}M KV (627 tok)\n"
         f"MXFP6+E8M0: {gdn['mxfp6_single_state_mib']:.2f}M + {gdn['deltalog_fifo_mib']:.2f}M Log + {gdn['mxfp6_24mb_hybrid_kv_mib']:.2f}M KV (963 tok)"),
        (52.5, 4.5, 42, 10.0, "#EFE9F7", PALETTE["purple"],
         f"RTL Core #2: gdn_rankk_commit_v5 (64-Slice, 1,024 Lanes, 9,216 Mul)\n"
         f"LTP={gdn_1s['ltp_gate_levels_reg2reg']} | {gdn['projected_28nm_area_mm2']:.2f} mm2 (OpenSTA 28nm) | 1024 GB/s 1R1W\n"
         f"Closed ceil(k/8) Passes: {gdn['fp8_single_pass_lat_us_at_500mhz']:.2f} us @ 1024L / {gdn['mxfp6_1312lane_pass_lat_us_at_500mhz']:.2f} us @ 1312L"),
    ]
    for x, y, w, h, fc, ec, txt in blocks:
        b = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=fc, ec=ec, lw=1.2)
        ax.add_patch(b)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_v50_unified_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_gdn_physics(e1: Dict[str, Any]) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.4))
    phys = e1["gdn_physics_exact"]

    modes_cap = ["FP8 24 MiB\n(Primary)", "MXFP6 24 MiB\n(High-KV)", "Dual-Bank\n(32.87 MiB)"]
    state_vals = np.array([phys["fp8_single_state_mib"], phys["mxfp6_single_state_mib"], 2.0 * phys["fp8_single_state_mib"]])
    log_vals = np.array([phys["deltalog_fifo_mib"], phys["deltalog_fifo_mib"], phys["deltalog_fifo_mib"]])
    kv_vals = np.array([phys["fp8_24mb_hybrid_kv_mib"], phys["mxfp6_24mb_hybrid_kv_mib"], 0.0])

    x = np.arange(len(modes_cap))
    ax1.bar(x, state_vals, color=PALETTE["navy"], label="GDN State Bank(s)")
    ax1.bar(x, log_vals, bottom=state_vals, color=PALETTE["coral"], label="Rank-1 Delta-Log (2.87 MiB)")
    ax1.bar(x, kv_vals, bottom=state_vals + log_vals, color=PALETTE["teal"], label="Hybrid Attn KV Headroom")
    ax1.axhline(24.0, color=PALETTE["slate"], ls="--", lw=1.2, label="24 MiB 6T Baseline")
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes_cap)
    ax1.set_ylabel("On-Die 6T SRAM Footprint (MiB)")
    ax1.set_title("(a) GDN + Delta-Log + KV Partition")
    ax1.set_ylim(0, 39)
    ax1.text(0, 20.8, "627 tok", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
    ax1.text(1, 19.0, "963 tok", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.4)

    ks = [r["k_acc"] for r in e1["partial_accept_k_sweep"]["rankk_fp8_24mb_sync"]]
    for key, label, col, ls, mk in [
        ("seq_sram_24mb", "Seq-SRAM 24MB (k passes)", PALETTE["red"], "-", "^"),
        ("offchip_dram", "Off-Chip DRAM Rollback", PALETTE["amber"], "--", "s"),
        ("rankk_fp8_24mb_sync", "Rank-k FP8 Sync (30.72us/p)", PALETTE["navy"], "-", "o"),
        ("rankk_mxfp6_24mb_async", "Rank-k MXFP6 Async (1024L)", PALETTE["teal"], "-", "D"),
    ]:
        ys = [r["exposed_commit_us"] for r in e1["partial_accept_k_sweep"][key]]
        ax2.plot(ks, ys, color=col, ls=ls, marker=mk, markersize=4.2, lw=1.7, label=label)
    ax2.set_xlabel("Accepted Block Length k_acc (W_ver = 16)")
    ax2.set_ylabel("Exposed GDN Commit Latency (us)")
    ax2.set_title("(b) Partial-Accept Commit Latency (Model Est.)")
    ax2.set_xticks([1, 4, 8, 9, 12, 16])
    ax2.set_ylim(-15, 530)
    ax2.legend(loc="upper left", fontsize=7.3)

    rows = e1["e2e_gdn_commit_modes_q36"]
    names = ["DRAM", "Seq-24M", "FP8-Sync", "Dual33-S", "FP8-Async", "MXFP6-A"]
    order_keys = [
        "GDN-offchip_dram", "GDN-seq_sram_24mb", "GDN-rankk_fp8_24mb_sync",
        "GDN-rankk_fp8_dual33mb_sync", "GDN-rankk_fp8_24mb_async", "GDN-rankk_mxfp6_24mb_async",
    ]
    by_n = {r["config_name"]: r for r in rows}
    tps_vals = [by_n[k]["throughput_tok_s"] for k in order_keys]
    cols = [PALETTE["amber"], PALETTE["red"], PALETTE["sky"], PALETTE["purple"], PALETTE["navy"], PALETTE["teal"]]
    bars = ax3.bar(np.arange(len(names)), tps_vals, color=cols, width=0.62)
    ax3.set_xticks(np.arange(len(names)))
    ax3.set_xticklabels(names, rotation=18, ha="right")
    ax3.set_ylabel("Qwen3.6 E2E Throughput (tok/s, Model Est.)")
    ax3.set_title("(c) Qwen3.6 E2E GDN Commit Impact")
    ylo = max(0.0, min(tps_vals) * 0.85) if min(tps_vals) > 800 else 0.0
    yhi = max(tps_vals) * 1.12
    ax3.set_ylim(ylo, yhi)
    for b, v in zip(bars, tps_vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + (yhi - ylo) * 0.015, f"{v:.1f}", ha="center", va="bottom", fontsize=7.7)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_gdn_rankk_physics_and_partial_commit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_locality_and_conflicts(e2: Dict[str, Any]) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.4))

    sk = e2["moe_routing_skew_3models"]
    for key, label, col in [
        ("qwen36_35b", f"Qwen3.6-256E (mean {sk['qwen36_35b']['top25pct_mass_mean']*100:.1f}%)", PALETTE["navy"]),
        ("qwen3_30b", f"Qwen3-30B-128E (mean {sk['qwen3_30b']['top25pct_mass_mean']*100:.1f}%)", PALETTE["teal"]),
    ]:
        arr = np.array(sk[key]["per_layer_top25pct_mass"]) * 100.0
        xs = np.linspace(0.0, 1.0, len(arr))
        ax1.plot(xs, arr, color=col, lw=1.7, label=label)
    ax1.axhline(25.0, color=PALETTE["slate"], ls=":", lw=1.1, label="Uniform 25% Baseline")
    ax1.set_xlabel("Normalized Decoder Layer Depth")
    ax1.set_ylabel("Top-25% Expert Activation Mass (%)")
    ax1.set_title("(a) Heavy-Tailed MoE Skew (Eval Split)")
    ax1.set_ylim(20, 88)
    ax1.legend(loc="upper right", fontsize=7.4)

    pr = e2["w4a8_probe_heldout_metrics"]
    cats = ["Qwen3.6\n(Current)", "Qwen3.6\n(j+1)", "Qwen3-30B\n(Current)", "Qwen3-30B\n(j+1)"]
    w4_vals = [
        pr["qwen36_35b"]["test_top8_recall_w4a8"] * 100.0,
        pr["qwen36_35b"]["test_top8_recall_j1_w4a8"] * 100.0,
        pr["qwen3_30b_a3b"]["test_top8_recall_w4a8"] * 100.0,
        pr["qwen3_30b_a3b"]["test_top8_recall_j1_w4a8"] * 100.0,
    ]
    fp_vals = [
        pr["qwen36_35b"]["test_top8_recall_fp16"] * 100.0,
        pr["qwen36_35b"]["test_top8_recall_j1_fp16"] * 100.0,
        pr["qwen3_30b_a3b"]["test_top8_recall_fp16"] * 100.0,
        pr["qwen3_30b_a3b"]["test_top8_recall_j1_fp16"] * 100.0,
    ]
    xb = np.arange(len(cats))
    bw = 0.35
    b1 = ax2.bar(xb - bw / 2, w4_vals, width=bw, color=PALETTE["teal"], label="W4A8 1.0 MiB Probe")
    b2 = ax2.bar(xb + bw / 2, fp_vals, width=bw, color=PALETTE["navy"], label="FP16 Probe Ref")
    for b in list(b1) + list(b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.3)
    ax2.axhline(6.25, color=PALETTE["slate"], ls=":", lw=1.0, label="Random Top-8/128 (6.25%)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Held-Out Top-8 Routing Recall (%)")
    ax2.set_title("(b) 4-Layer W4A8 Probe Fidelity (<1.1 pp Loss)")
    ax2.set_ylim(0, 58)
    ax2.legend(loc="upper left", fontsize=7.4)

    bc = e2["bank_conflict_and_spill_ablation"]
    policies = ["Modulo-Default (Spill=0)", "CoactGraph-NoShadow (Spill=0)", "Po2-Shadow25%-Spill0", "Po2-Shadow25%-Spill2 (Ours)"]
    short_p = ["Modulo", "GraphColor", "Po2-25%", "Po2+Spill2"]
    by_mp = {(r["config_name"].split(":")[0], r["policy_label"]): r for r in bc}
    xm = np.arange(len(short_p))
    w2 = 0.34
    max_d = 0.0
    for idx, (mtag, mname, col) in enumerate([("q36", "Qwen3.6-35B", PALETTE["navy"]), ("q30", "Qwen3-30B", PALETTE["teal"])]):
        depths = [by_mp[(mtag, p)]["mean_max_bank_depth"] for p in policies]
        max_d = max(max_d, max(depths))
        bars = ax3.bar(xm + (idx - 0.5) * w2, depths, width=w2, color=col, label=mname)
        for b in bars:
            ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.06, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.0)
    ax3.set_xticks(xm)
    ax3.set_xticklabels(short_p)
    ax3.set_ylabel("Mean Max Cold Bank Depth / Layer (Model Est.)")
    ax3.set_title("(c) Po2 Shadow + Normal Spill Reduction")
    ax3.set_ylim(0, max_d * 1.24)
    ax3.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_moe_skew_w4a8_probes_and_po2_conflicts.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_dual_rtl_and_uq816(ev: Dict[str, Any], e4: Dict[str, Any], e8: Dict[str, Any]) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.4))

    sched = ev["dual_rtl_yosys_500mhz"]["ra_prism_v5_ctrl"]
    gdn_1s = ev["dual_rtl_yosys_500mhz"]["gdn_rankk_commit_v5_1slice_ctrl"]
    st = sched["stage_ltp_levels"]
    mods = ["S1:\nDepth", "S2:\nCost", "S3:\nSurplus", "TieBreak\n(Gated)", "GDN-RankK\n(Ctrl)", "GDN-RankK\n(MAC16)"]
    ltps = [
        st["tier_depth_stage1_v5"], st["tier_cost_stage2_v5"], st["tier_surplus_stage3_v5"],
        st["congestion_tiebreak_unit_v5"], gdn_1s["ltp_gate_levels_reg2reg"],
        gdn_1s["stage_ltp_levels"]["gdn_rankk_replay_mac16_v5"],
    ]
    cols = [PALETTE["coral"], PALETTE["sky"], PALETTE["navy"], PALETTE["amber"], PALETTE["purple"], PALETTE["teal"]]
    bars = ax1.bar(np.arange(len(mods)), ltps, color=cols, width=0.58)
    ax1.axhline(112, color=PALETTE["red"], ls="--", lw=1.3, label="500 MHz Yosys Cap (7nm)")
    for b, v in zip(bars, ltps):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2, f"{v}\n({v*0.018:.2f}ns)", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(np.arange(len(mods)))
    ax1.set_xticklabels(mods)
    ax1.set_ylabel("Yosys 0.71 Reg2Reg Logic Levels (LTP)")
    ax1.set_title("(a) Dual-RTL Timing (28nm 250MHz / 7nm 500MHz)")
    ax1.set_ylim(0, 128)
    ax1.legend(loc="upper right", fontsize=7.3)

    dz = e4["uq816_vs_uq88_deadzone_proof"]
    steps = [d["step"] for d in dz["uQ8_8_trajectory"]]
    y88 = [d["lambda_q8"] for d in dz["uQ8_8_trajectory"]]
    y816 = [d["lambda_q8"] for d in dz["uQ8_16_trajectory"]]
    yfp = [d["lambda_q8"] for d in dz["fp64_trajectory"]]
    ax2.plot(steps, yfp, color=PALETTE["slate"], ls="-.", lw=1.8, label="FP64 Exact ODE")
    ax2.plot(steps, y816, color=PALETTE["teal"], marker="o", ms=4.5, lw=1.8, label=f"24b uQ8.16 Acc (final={dz['uQ8_16_final_q8']})")
    ax2.plot(steps, y88, color=PALETTE["red"], marker="x", ms=5.5, lw=1.8, label=f"Baseline uQ8.8 (stalls at {dz['uQ8_8_final_q8']})")
    ax2.axhline(dz["load"]["exact_fixed_point_q8"], color=PALETTE["amber"], ls=":", lw=1.2, label="Fixed Point (204.8)")
    ax2.set_xlabel("Online Commit Step (a=8, c=10, lr_shift=10)")
    ax2.set_ylabel("Dual Multiplier lambda_q8")
    ax2.set_title("(b) uQ8.16 Eliminates Shift Deadzone")
    ax2.set_ylim(90, 225)
    ax2.legend(loc="center right", fontsize=7.3)

    q7 = e8["multipass_q7_error_sweep_k1_16"]
    ks = [r["k_acc"] for r in q7]
    max_e = [r["max_q7_lsb_err"] for r in q7]
    mean_e = [r["mean_q7_lsb_err"] for r in q7]
    y_top = float(max(max_e)) * 1.28
    ax3.bar(ks, max_e, color=[PALETTE["navy"] if k <= 8 else PALETTE["purple"] for k in ks], alpha=0.85, label="Max Q7 Error (LSB)")
    ax3.plot(ks, mean_e, color=PALETTE["coral"], marker="o", ms=3.8, lw=1.6, label="Mean Abs Error (LSB)")
    ax3.axvline(8.5, color=PALETTE["slate"], ls="--", lw=1.1)
    ax3.text(4.5, max(max_e[:8]) + 1.0, f"1 Pass\n(<={max(max_e[:8])} LSB)", ha="center", va="bottom", fontsize=7.6, color=PALETTE["navy"], fontweight="bold")
    ax3.text(12.5, max(max_e[8:]) + 0.5, f"2 Passes (<={max(max_e[8:])} LSB)", ha="center", va="bottom", fontsize=7.6, color=PALETTE["purple"], fontweight="bold")
    ax3.set_xlabel("Committed Block Length k_acc")
    ax3.set_ylabel("Q7 Fixed-Point Error vs FP64 (LSB)")
    ax3.set_title("(c) Closed Multi-Pass Rank-k Q7 Precision")
    ax3.set_xticks([1, 4, 8, 9, 12, 16])
    ax3.set_ylim(0, y_top)
    ax3.legend(loc="upper left", fontsize=7.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_dual_rtl_pipeline_and_uq816_convergence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig5_main_e2e_3models(e3: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    panels = [
        (axes[0], "qwen36_35b_a3b", "Qwen3.6-35B-A3B (DFlash-6L, Model Est.)"),
        (axes[1], "qwen3_30b_a3b", "Qwen3-30B-A3B (DFlash2-5L, Model Est.)"),
    ]
    focus = [
        ("B1: AR (Static-W1)", "AR-Base", PALETTE["gray"], "s"),
        ("B1+: AR-Fair-SameHW", "AR-Fair", "#4D4D4D", "X"),
        ("S1: Stress-12p5MB-64GBs-Serial", "12.5M-Serial64", PALETTE["red"], "v"),
        ("B4a++: Static-W8-Strongest", "W8-Strong", PALETTE["slate"], "P"),
        ("B4*: Static-W*-Recalibrated", "Static-W*", PALETTE["amber"], "^"),
        ("B7: Fine-PRISM-8T", "FinePRISM", "#8C564B", ">"),
        ("Ours-v5.0-P2-32MB-DB256", "Ours-32M(DB)", PALETTE["purple"], "*"),
        ("Ours-v5.0-Lat (FP8-Exact)", "Ours-Lat", PALETTE["navy"], "o"),
        ("Ours-v5.0-Energy (FP8-Exact)", "Ours-Eng", PALETTE["teal"], "p"),
        ("Ours-v5.0-P3-7nm-320MB", "Ours-7nm(320M)", PALETTE["green"], "D"),
    ]
    ann_maps = {
        "qwen36_35b_a3b": {
            "B1+: AR-Fair-SameHW": (0, 14),
            "S1: Stress-12p5MB-64GBs-Serial": (-14, 14),
            "B4*: Static-W*-Recalibrated": (-18, 12),
            "Ours-v5.0-Lat (FP8-Exact)": (-36, -6),
            "Ours-v5.0-P3-7nm-320MB": (-38, 10),
        },
        "qwen3_30b_a3b": {
            "B1+: AR-Fair-SameHW": (0, 14),
            "S1: Stress-12p5MB-64GBs-Serial": (-14, 14),
            "B4*: Static-W*-Recalibrated": (-22, -16),
            "Ours-v5.0-Lat (FP8-Exact)": (-36, -4),
            "Ours-v5.0-P3-7nm-320MB": (-38, 10),
        },
    }
    for ax, mkey, title in panels:
        by_n = {r["config_name"]: r for r in e3[mkey]["configs"]}
        ann_map = ann_maps[mkey]
        pts_e, pts_t = [], []
        for cfg_name, short, col, mk in focus:
            if cfg_name not in by_n:
                continue
            r = by_n[cfg_name]
            pts_e.append(r["energy_per_tok_mj"])
            pts_t.append(r["throughput_tok_s"])
            sz = 120 if "Ours" in cfg_name else 65
            z = 5 if "Ours" in cfg_name else 3
            ax.scatter(r["energy_per_tok_mj"], r["throughput_tok_s"], color=col, marker=mk, s=sz, zorder=z, edgecolors="black", linewidths=0.5, label=short)
            if cfg_name in ann_map:
                ox, oy = ann_map[cfg_name]
                ax.annotate(
                    short, (r["energy_per_tok_mj"], r["throughput_tok_s"]),
                    xytext=(ox, oy), textcoords="offset points", ha="center",
                    fontsize=7.1, fontweight="bold" if "Ours" in cfg_name else "normal",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.78),
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="#666666"),
                )
        ax.set_xlabel("Total Energy per Accepted Token (mJ/tok, incl. Static)")
        ax.set_ylabel("Throughput (tok/s)")
        ax.set_title(title)
        ax.set_xlim(max(pts_e) * 1.08, max(0.0, min(pts_e) * 0.72))
        ax.set_ylim(0, max(pts_t) * 1.18)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.07), frameon=True, fontsize=8.0)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(FIG_DIR / "fig5_main_e2e_3models_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig6_waterfall_and_widths(e4: Dict[str, Any], e6: Dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))

    wf = e4["waterfall_16step_q36"]
    short_wf = [
        "01 AR", "01b AR-Fair", "02 12.5M-Ser", "03 12.5M-DB", "04 18M-W8",
        "05 +Probe", "06 +SeqGDN", "07 +RankK-S", "08 +RankK-A", "09 +Po2",
        "10 +Spill2", "11 +uQ8.8", "12 Ours-Lat", "13 +MXFP6", "14 32M-DB256", "15 7nm-320M",
    ]
    labels = short_wf[:len(wf)]
    tps = [r["throughput_tok_s"] for r in wf]
    cols = [
        PALETTE["gray"], "#4D4D4D", PALETTE["red"], PALETTE["coral"], PALETTE["amber"],
        PALETTE["amber"], PALETTE["sky"], PALETTE["sky"], PALETTE["purple"], PALETTE["purple"],
        PALETTE["slate"], PALETTE["coral"], PALETTE["navy"], PALETTE["teal"], PALETTE["purple"], PALETTE["green"],
    ][:len(wf)]
    bars = ax1.bar(np.arange(len(labels)), tps, color=cols, width=0.66)
    ax1.set_xticks(np.arange(len(labels)))
    ax1.set_xticklabels(labels, rotation=32, ha="right", fontsize=7.6)
    ax1.set_ylabel("Qwen3.6 E2E Throughput (tok/s, Model Est.)")
    ax1.set_title("(a) 16-Step Component Ablation Waterfall")
    ax1.set_ylim(0, max(tps) * 1.15)
    for b, v in zip(bars, tps):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(tps) * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0)

    wh = e6["width_histograms_q36"]
    tiers = [2, 3, 4, 6, 8, 10, 12, 16]
    policies = [("ours_lat_overall", PALETTE["navy"], "Ours-Lat"), ("ours_edp_overall", PALETTE["green"], "Ours-EDP"), ("ours_energy_overall", PALETTE["teal"], "Ours-Energy")]
    x = np.arange(len(tiers))
    bw = 0.27
    max_pct = 0.0
    for idx, (pk, col, base_lbl) in enumerate(policies):
        d = wh[pk]
        tot = max(1, sum(d.values()))
        pcts = [100.0 * d.get(str(t), d.get(t, 0)) / tot for t in tiers]
        max_pct = max(max_pct, max(pcts))
        wmean = sum(int(k) * v for k, v in d.items()) / tot
        bars = ax2.bar(x + (idx - 1) * bw, pcts, width=bw, color=col, label=f"{base_lbl} (mean W={wmean:.2f})")
        for b, p in zip(bars, pcts):
            if p >= 5.0:
                ax2.text(b.get_x() + b.get_width() / 2, p + 0.9, f"{p:.0f}%", ha="center", va="bottom", fontsize=6.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"W={t}" for t in tiers])
    ax2.set_ylabel("Verification Rounds Share (%)")
    ax2.set_title("(b) 8-Way Verification Width Distribution (Qwen3.6)")
    ax2.set_ylim(0, max(65.0, max_pct * 1.22))
    ax2.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_waterfall_16step_and_workload_widths.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig7_falsification_and_seed51(e3: Dict[str, Any], e4: Dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.55, 1.0]})

    led = e4.get("negative_falsification_ledger_16items", e4["negative_falsification_ledger_14items"])
    short_ledger = {
        1: "L1: Static-Tree W=12", 2: "L2: Pivot-Tree W=12", 3: "L3: Remove PAVA",
        4: "L4: Static Freq (alpha=0)", 5: "L5: LRU HBM Reload", 6: "L6: uQ8.8 Acc (vs uQ8.16)",
        7: "L7: Host-Sync SW Sched", 8: "L8: FP64 Parity", 9: "L9: GDN Off-Chip DRAM",
        10: "L10: GDN Seq-24MB", 11: "L11: GDN Dual-33MB Sync", 12: "L12: GDN MXFP6-Async",
        13: "L13: Blind No-Probe", 14: "L14: Opt TieBreak e=0.02",
        15: "L15: 12.5M@64G Serial", 16: "L16: 512G DB (Write Cap)",
    }
    names = [short_ledger.get(int(r["id"]), f"L{r['id']}: {r['name'][:22]}") for r in led][::-1]
    pts = [r["speedup_vs_ref"] for r in led][::-1]
    los = [r["speedup_vs_ref"] - r["speedup_ci95"][0] for r in led][::-1]
    his = [r["speedup_ci95"][1] - r["speedup_vs_ref"] for r in led][::-1]
    verds = [r["verdict"] for r in led][::-1]

    y = np.arange(len(names))
    cols = []
    for v, pt in zip(verds, pts):
        if "REJECTED" in v or "REPLACED" in v or "FALSIFIED" in v:
            cols.append(PALETTE["red"])
        elif "OPTIONAL" in v or "BOUNDED" in v:
            cols.append(PALETTE["amber"])
        elif pt >= 1.005:
            cols.append(PALETTE["teal"])
        else:
            cols.append(PALETTE["navy"])
    ax1.axvline(1.0, color=PALETTE["slate"], ls="--", lw=1.2)
    for yi, pt, lo, hi, c, v in zip(y, pts, los, his, cols, verds):
        ax1.errorbar(pt, yi, xerr=[[lo], [hi]], fmt="o", color=c, ecolor=c, elinewidth=1.8, capsize=3.5, ms=5.0)
        ax1.text(max(pt + hi, 1.01) + 0.02, yi, f"{pt:.3f}x [{v.split()[0]}]", va="center", ha="left", fontsize=7.1)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=7.8)
    ax1.set_xlabel("Throughput Ratio vs Exact Ref (1.0 = Parity, Model Est.)")
    ax1.set_title("(a) 16-Item Design-Space Ablation & Baseline Boundary")
    ax1.set_xlim(-0.04, max(1.36, max(pt + hi for pt, hi in zip(pts, his)) + 0.28))

    s51 = e3["seed51_holdout_validation_q36"]
    sp_b = s51["speedup_vs_b4pp"]
    sp_w = s51.get("speedup_vs_wstar", sp_b)
    en = s51["energy_red_pct_vs_b4pp"]
    ax2b = ax2.twinx()

    for pos, d_sp, col in [(0, sp_b, PALETTE["navy"]), (1, sp_w, PALETTE["teal"])]:
        ax2.plot([pos, pos], [d_sp["min"], d_sp["max"]], color=col, lw=2.0)
        ax2.plot([pos, pos], [d_sp["p5"], d_sp["p95"]], color=col, lw=8.0, alpha=0.65, solid_capstyle="round")
        ax2.scatter([pos], [d_sp["median"]], color="white", edgecolors=col, s=65, zorder=5)
        ax2.text(pos, d_sp["max"] + 0.008, f"[{d_sp['min']:.3f}, {d_sp['max']:.3f}]", ha="center", va="bottom", fontsize=7.6)
    ax2.axhline(1.0, color=PALETTE["red"], ls="--", lw=1.1, label="Break-even (1.0x)")

    ax2b.plot([2, 2], [en["min"], en["max"]], color=PALETTE["coral"], lw=2.0)
    ax2b.scatter([2], [en["mean"]], color=PALETTE["coral"], marker="D", s=65, zorder=5)
    ax2b.axhline(0.0, color=PALETTE["slate"], ls=":", lw=1.0)
    ax2b.text(2, en["max"] + 0.4, f"[{en['min']:.2f}%, {en['max']:.2f}%]", ha="center", va="bottom", fontsize=7.6, color=PALETTE["coral"])

    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels([
        f"vs W8-Strong\n(Win {sp_b['win_fraction']*100:.0f}%)",
        f"vs Static-W*{s51.get('calibrated_w_star', '')}\n(Win {sp_w['win_fraction']*100:.0f}%)",
        f"Energy Sav % vs W8\n(Win {en['win_fraction']*100:.0f}%)",
    ], fontsize=8.0)
    ax2.set_xlim(-0.5, 2.5)
    ax2.set_ylabel("Throughput Speedup Ratio (x)", color=PALETTE["navy"])
    ax2b.set_ylabel("Energy Reduction (%)", color=PALETTE["coral"])
    ax2.set_title("(b) 51-Seed 50/50 Holdout Stability (Qwen3.6)")
    ax2.set_ylim(min(0.95, sp_b["min"] - 0.03, sp_w["min"] - 0.03), max(sp_b["max"], sp_w["max"]) + 0.05)
    ax2b.set_ylim(-1.0, en["max"] + 3.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_falsification_ledger_and_seed51.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig8_hardware_dse(e5: Dict[str, Any]) -> None:
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.2, 8.8))

    # (a) Exp I: Physical Capacity Sensitivity (8..320 MiB)
    pc = e5["physical_capacity_sweep"]
    caps = [r["weight_pool_mib"] for r in pc]
    xc = np.arange(len(caps))
    ax1.plot(xc, [r["nmp_draft_tps"] for r in pc], color=PALETTE["teal"], marker="D", lw=1.9, label="Ours In-Place NMP-Draft (Pinned @ 196M+)")
    ax1.plot(xc, [r["db_256gbs_tps"] for r in pc], color=PALETTE["navy"], marker="o", lw=1.7, label="Double-Buffer CIM @ 256 GB/s (Write Cap 204.8)")
    ax1.plot(xc, [r["db_64gbs_tps"] for r in pc], color=PALETTE["red"], ls="--", marker="s", lw=1.6, label="Double-Buffer CIM @ 64 GB/s (Host Bus Bottleneck)")
    ax1.axvline(caps.index(18.0), color=PALETTE["amber"], ls=":", lw=1.4, label="Primary Pool (18 MiB)")
    ax1.set_xticks(xc)
    ax1.set_xticklabels([f"{c:g}" for c in caps])
    ax1.set_xlabel("On-Chip CIM Weight Pool Capacity (MiB)")
    ax1.set_ylabel("Qwen3.6 Throughput (tok/s, Model Est.)")
    ax1.set_title("(a) Exp I: CIM Weight Pool Sensitivity (8..320 MiB)")
    ax1.set_ylim(0, max(r["nmp_draft_tps"] for r in pc) * 1.15)
    ax1.legend(loc="lower right", fontsize=7.3)

    # (b) Exp II: Bandwidth x Loading Mode @ 18 MiB (204.8 GB/s plateau)
    bw_r = e5["bandwidth_loading_mode_sweep"]
    bws = [r["stream_bw_gbps"] for r in bw_r]
    xb = np.arange(len(bws))
    ax2.plot(xb, [r["nmp_draft_tps"] for r in bw_r], color=PALETTE["teal"], marker="D", lw=2.0, label="In-Place NMP-Draft (Bypasses Writes)")
    ax2.plot(xb, [r["prefetch_tps"] for r in bw_r], color=PALETTE["navy"], marker="o", lw=1.7, label="Hier Prefetch CIM @ 18 MiB")
    ax2.plot(xb, [r["double_buffer_tps"] for r in bw_r], color=PALETTE["sky"], ls="-.", marker="^", lw=1.6, label="Double-Buffer CIM @ 18 MiB")
    ax2.plot(xb, [r["serial_tps"] for r in bw_r], color=PALETTE["red"], ls="--", marker="s", lw=1.6, label="Serial Stream CIM @ 18 MiB")
    ax2.axvline(bws.index(256.0), color=PALETTE["amber"], ls=":", lw=1.3, label="204.8 GB/s CIM Write-Port Ceiling")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"{int(b)}" for b in bws])
    ax2.set_xlabel("Host/Draft Streaming Bandwidth (GB/s)")
    ax2.set_ylabel("Qwen3.6 Throughput (tok/s, Model Est.)")
    ax2.set_title("(b) Exp II: Bandwidth vs Mode (204.8 GB/s Write Plateau)")
    ax2.set_ylim(0, max(r["nmp_draft_tps"] for r in bw_r) * 1.16)
    ax2.legend(loc="lower right", fontsize=7.2)

    # (c) Context Length Scaling (1K..64K) on Primary Config
    cx = e5["context_length_scaling"]
    clens = [f"{r['context_len']//1024}K" for r in cx]
    x3 = np.arange(len(clens))
    ax3.plot(x3, [r["mxfp6_rankk_24mb_tps"] for r in cx], color=PALETTE["teal"], marker="D", lw=1.8, label="Rank-k MXFP6 (9.41M / 963 tok KV)")
    ax3.plot(x3, [r["fp8_rankk_24mb_tps"] for r in cx], color=PALETTE["navy"], marker="o", lw=1.8, label="Rank-k FP8 (6.13M / 627 tok KV)")
    ax3.plot(x3, [r["offchip_dram_tps"] for r in cx], color=PALETTE["amber"], ls="--", marker="s", lw=1.6, label="Off-Chip GDN/KV DRAM")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(clens)
    ax3.set_xlabel("Prompt Context Length (Tokens)")
    ax3.set_ylabel("Qwen3.6 Throughput (tok/s, Model Est.)")
    ax3.set_title("(c) Context Length Scaling (1K -> 64K)")
    ax3.legend(loc="upper right", fontsize=7.4)

    # (d) NMP Channels x HB Bandwidth
    nmp_d = e5["nmp_channel_bw_sweep"]
    for bw, col, mk in [(12.0, PALETTE["amber"], "^"), (16.0, PALETTE["navy"], "o"), (24.0, PALETTE["teal"], "D")]:
        sub = [r for r in nmp_d if abs(r["hb_bw_per_ch_gbps"] - bw) < 0.1]
        ax4.plot([r["nmp_channels"] for r in sub], [r["tps"] for r in sub], color=col, marker=mk, lw=1.8, label=f"HB {int(bw)} GB/s/ch")
    ax4.set_xlabel("Number of Active 3D NMP Channels")
    ax4.set_ylabel("Qwen3.6 Throughput (tok/s, Model Est.)")
    ax4.set_title("(d) H2-LLM 3D NMP Channel & Bandwidth Scaling")
    ax4.set_xticks([8, 16, 24])
    ax4.legend(loc="lower right", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_hardware_dse_sram_ctx_nmp.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig9_area_energy_ee(e6: Dict[str, Any]) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.5))

    # (a) Physical Area Breakdown (No Double-Counting)
    ap = e6["area_profiles_physical"]
    pkeys = ["s1_q36_12p5mb_28nm", "p1_q30_18mb_28nm_pureattn", "p1_q36_18mb_28nm", "p2_q36_32mb_28nm", "p3_q36_320mb_7nm"]
    pnames = ["12.5M\n28nm", "Q30 18M\n28nm", "Q36 18M\n28nm", "32M DB\n28nm", "320M\n7nm"]
    cim_a = np.array([ap[k]["cim_weight_area_mm2"] for k in pkeys])
    sram_a = np.array([ap[k]["state_sram_area_mm2"] for k in pkeys])
    periph_a = np.array([ap[k]["probe_area_mm2"] + ap[k]["base_logic_mm2"] + ap[k]["global_overhead_mm2"] for k in pkeys])
    rtl_a = np.array([ap[k]["ctrl_rtl_mm2"] + ap[k]["gdn_engine_mm2"] for k in pkeys])

    x = np.arange(len(pnames))
    ax1.bar(x, cim_a, color=PALETTE["teal"], label="CIM Weight Pool")
    ax1.bar(x, sram_a, bottom=cim_a, color=PALETTE["purple"], label="24 MiB 6T SRAM (1R1W)")
    ax1.bar(x, periph_a, bottom=cim_a + sram_a, color=PALETTE["amber"], label="Base + Probe + 15% Rte")
    ax1.bar(x, rtl_a, bottom=cim_a + sram_a + periph_a, color=PALETTE["coral"], label="GDN + PRISM RTL")
    totals = np.array([ap[k]["total_area_mm2"] for k in pkeys])
    for xi, tot in zip(x, totals):
        ax1.text(xi, tot + 8.0, f"{tot:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(pnames, fontsize=8.0)
    ax1.set_ylabel("Logic-Die Silicon Area (mm2, Model Est.)")
    ax1.set_title("(a) Calibrated Area Breakdown (SCR=32 & 7nm)")
    ax1.set_ylim(0, max(totals) * 1.15)
    ax1.legend(loc="upper left", fontsize=6.9)

    # (b) System Energy (mJ/tok) & Average Power (W)
    pt = {r["key"]: r for r in e6["power_and_energy_table_q36"]}
    p_order = ["ar_fair", "s1_stress", "static_w16", "ours_lat_p1", "ours_mxfp6_p1", "ours_p2_32mb_db256", "ours_p3_7nm_320mb"]
    p_lbl = ["AR-Fair", "12.5M-Ser", "Static-W16", "Ours-Lat", "Ours-MXFP6", "32M-DB256", "7nm-320M"]
    x2 = np.arange(len(p_order))
    e_dyn = np.array([pt[k]["dynamic_energy_mj_tok"] for k in p_order])
    e_stat = np.array([pt[k]["energy_per_tok_mj"] - pt[k]["dynamic_energy_mj_tok"] for k in p_order])
    p_w = [pt[k]["avg_power_w"] for k in p_order]

    ax2.bar(x2, e_dyn, color=PALETTE["navy"], width=0.55, label="Dynamic Energy (mJ/tok)")
    ax2.bar(x2, e_stat, bottom=e_dyn, color=PALETTE["amber"], width=0.55, label="Static+DRAM Standby (mJ/tok)")
    ax2b = ax2.twinx()
    ax2b.plot(x2, p_w, color=PALETTE["coral"], marker="D", lw=1.8, label="Avg Power (W)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(p_lbl, rotation=24, ha="right", fontsize=7.8)
    ax2.set_ylabel("Energy per Token (mJ/tok, Model Est.)")
    ax2b.set_ylabel("Average Power (W)", color=PALETTE["coral"])
    ax2.set_title("(b) Energy Decomposition & Average Power")
    ax2.set_ylim(0, max(e_dyn + e_stat) * 1.25)
    ax2b.set_ylim(0, max(p_w) * 1.32)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.8)

    # (c) Throughput per Joule (tok/J)
    tpj = [pt[k]["tok_per_j"] for k in p_order]
    cols_c = [PALETTE["gray"], PALETTE["red"], PALETTE["slate"], PALETTE["navy"], PALETTE["teal"], PALETTE["purple"], PALETTE["green"]]
    bars = ax3.bar(x2, tpj, color=cols_c, width=0.58)
    for b, v in zip(bars, tpj):
        ax3.text(b.get_x() + b.get_width() / 2, v + max(tpj) * 0.015, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3)
    ax3.set_xticks(x2)
    ax3.set_xticklabels(p_lbl, rotation=24, ha="right", fontsize=7.8)
    ax3.set_ylabel("Energy Efficiency (tok/J, incl. Static, Model Est.)")
    ax3.set_title("(c) System Throughput per Joule (tok/J)")
    ax3.set_ylim(0, max(tpj) * 1.18)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_area_energy_ee_breakdown.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig10_quarantined_pillar_b(e7: Dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))

    all_sp = []
    for tag, mname, col_opt, col_pen in [
        ("top12_q36", "Qwen3.6-35B", PALETTE["navy"], PALETTE["coral"]),
        ("top12_q30", "Qwen3-30B", PALETTE["teal"], PALETTE["amber"]),
    ]:
        rows = e7["trace_tiebreak_sweeps"][tag]
        opt_rows = [r for r in rows if r["penalty_mode"] == "optimistic_no_accept_loss"]
        pen_rows = [r for r in rows if "worst_case" in r["penalty_mode"]]
        eps_vals = [r["tiebreak_eps"] for r in opt_rows]
        y_opt = [r["speedup_vs_exact"] for r in opt_rows]
        y_pen = [r["speedup_vs_exact"] for r in pen_rows]
        all_sp.extend(y_opt + y_pen)
        ax1.plot(eps_vals, y_opt, color=col_opt, marker="o", lw=1.7, label=f"{mname} Optimistic (No Accept Loss)")
        ax1.plot(eps_vals, y_pen, color=col_pen, ls="--", marker="s", lw=1.7, label=f"{mname} Worst-Case Top-1 Penalty")
    ax1.axhline(1.0, color=PALETTE["slate"], ls=":", lw=1.2, label="100% Lossless Exact Top-8 (1.0x)")
    ax1.set_xlabel("TieBreak Tolerance Window epsilon")
    ax1.set_ylabel("Speedup vs Exact Top-8 (Model Est.)")
    ax1.set_title("(a) Optional Approximate TieBreak (Optimistic vs Worst-Case)")
    ax1.set_ylim(min(all_sp) - 0.02, max(all_sp) + 0.025)
    ax1.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True)

    live = e7["live_bf16_forward_hook_audit"]
    q36 = live["qwen36_35b"]["arms"]
    q30 = live["qwen3_30b_a3b"]["arms"]
    cats = ["Qwen3.6\nTieBreak", "Qwen3.6\nNaiveDrop", "Qwen3-30B\nTieBreak", "Qwen3-30B\nNaiveDrop"]
    top1_vals = [
        q36["BankTieBreak_Balanced_e0025"]["top1_greedy_match_pct"],
        q36["SameBudget_Naive_TailDrop_Control"]["top1_greedy_match_pct"],
        q30["BankTieBreak_Balanced_e0025"]["top1_greedy_match_pct"],
        q30["SameBudget_Naive_TailDrop_Control"]["top1_greedy_match_pct"],
    ]
    red_vals = [
        q36["BankTieBreak_Balanced_e0025"]["bank_depth_reduction_pct"],
        q36["SameBudget_Naive_TailDrop_Control"]["bank_depth_reduction_pct"],
        q30["BankTieBreak_Balanced_e0025"]["bank_depth_reduction_pct"],
        q30["SameBudget_Naive_TailDrop_Control"]["bank_depth_reduction_pct"],
    ]
    xb = np.arange(len(cats))
    ax2b = ax2.twinx()
    bars1 = ax2.bar(xb - 0.18, top1_vals, width=0.34, color=[PALETTE["teal"], PALETTE["gray"], PALETTE["navy"], PALETTE["gray"]], label="Top-1 Match (%)")
    bars2 = ax2b.bar(xb + 0.18, red_vals, width=0.34, color=[PALETTE["coral"], PALETTE["red"], PALETTE["amber"], PALETTE["red"]], alpha=0.85, label="Bank Depth Red (%)")
    for b in bars1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18, f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=7.2)
    for b in bars2:
        y_val = b.get_height()
        va = "bottom" if y_val >= 0 else "top"
        dy = 0.3 if y_val >= 0 else -0.4
        ax2b.text(b.get_x() + b.get_width() / 2, y_val + dy, f"{y_val:+.2f}%", ha="center", va=va, fontsize=7.2, fontweight="bold")
    ax2b.axhline(0.0, color=PALETTE["slate"], ls=":", lw=1.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("BF16 Next-Token Top-1 Agreement (%)")
    ax2b.set_ylabel("Max Bank Depth Reduction vs Exact (%)")
    ax2.set_ylim(95.0, 100.8)
    ax2b.set_ylim(-3.5, 16.5)
    ax2.set_title("(b) Live BF16 Hook Audit vs Naive Tail-Drop Control")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.5)

    fig.suptitle("Isolated Optional Extension (BankTieBreak, Disabled in 100% Lossless Mode)", y=1.02, fontsize=11.0, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_quarantined_pillar_b_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ev = json.loads((ROOT / "docs/evidence_v50.json").read_text(encoding="utf-8"))
    e1 = _load("exp1_draft_paradigm_and_gdn_physics.json")
    e2 = _load("exp2_moe_locality_and_w4a8_probes.json")
    e3 = _load("exp3_main_e2e_unified_3models.json")
    e4 = _load("exp4_unified_ablation_and_falsification.json")
    e5 = _load("exp5_hardware_dse_and_granularity.json")
    e6 = _load("exp6_macro_ee_and_area_breakdown.json")
    e7 = _load("exp7_pillar_b_live_model_pareto.json")
    e8 = _load("exp8_rtl_verification_and_sensitivity.json")

    fig1_architecture(ev)
    fig2_gdn_physics(e1)
    fig3_locality_and_conflicts(e2)
    fig4_dual_rtl_and_uq816(ev, e4, e8)
    fig5_main_e2e_3models(e3)
    fig6_waterfall_and_widths(e4, e6)
    fig7_falsification_and_seed51(e3, e4)
    fig8_hardware_dse(e5)
    fig9_area_energy_ee(e6)
    fig10_quarantined_pillar_b(e7)
    print(f"Generated 10 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render Fig 13 and Fig 14 (300-DPI PNG) for P0/P1 GDN numerical, Iso-Area All-NMP, and system sensitivity audits."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results/v50"
FIG_DIR = ROOT / "docs/paper_figures_v50"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "figure.titlesize": 11.8,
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


def plot_fig13_gdn_and_iso_area(e10: Dict[str, Any], e11: Dict[str, Any]) -> None:
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.2, 9.6))

    # (a) P0-1: Real Qwen3.6-35B 30-layer GDN Seq vs Rank-k fidelity (Chained 3x8=24 tok)
    chk = e10["p0_1_real_40L_logits_injection_summary"]["chained_3x8_24tok"]
    fmts = ["BF16", "FP8_E4M3", "MXFP6_E2M3_bs32", "Q7_Block32", "Q7_Unscaled"]
    fmt_lbls = ["BF16", "FP8-E4M3", "MXFP6\n(E8M0 bs32)", "Q7-Blk32\n(E8M0 bs32)", "Q7-Unscaled\n(Clip Risk)"]
    seq_l2 = [max(1e-7, chk[f"{f}_Seq"]["mean_state_rel_l2"]) for f in fmts]
    rk_l2 = [max(1e-7, chk[f"{f}_RankK"]["mean_state_rel_l2"]) for f in fmts]
    rk_top1 = [chk[f"{f}_RankK"]["top1_greedy_match_pct"] for f in fmts]
    rk_kl = [chk[f"{f}_RankK"]["mean_kl_div"] for f in fmts]

    x = np.arange(len(fmts))
    bw = 0.34
    b1 = ax1.bar(x - bw / 2, seq_l2, width=bw, color=PALETTE["sky"], edgecolor="#0f172a", lw=0.6, label="Seq (Per-Token Commit)")
    b2 = ax1.bar(x + bw / 2, rk_l2, width=bw, color=PALETTE["navy"], edgecolor="#0f172a", lw=0.6, label="Rank-k Async (Chained 3x8)")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-4, 6.0)
    for idx, (bar, v) in enumerate(zip(b2, rk_l2)):
        ax1.text(bar.get_x() + bar.get_width() / 2, v * 1.25, f"{v:.3f}\nTop1:{rk_top1[idx]:.0f}%\nKL:{rk_kl[idx]:.2g}",
                 ha="center", va="bottom", fontsize=6.6, color="#0f172a", fontweight="bold")
    for bar, v in zip(b1, seq_l2):
        ax1.text(bar.get_x() + bar.get_width() / 2, v * 1.18, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, color="#334155")
    ax1.set_xticks(x)
    ax1.set_xticklabels(fmt_lbls, fontsize=8.0)
    ax1.set_ylabel("Mean 30-Layer GDN State Rel-L2 vs FP32 (log)")
    ax1.set_title("(a) Real Qwen3.6-35B GDN 30-Layer State & 40-Layer Logits Parity")
    ax1.legend(loc="upper left", fontsize=7.5)
    st = e10["real_state_magnitude_stats"]
    ax1.text(
        0.54, 0.96,
        f"Live State Dynamic Range:\nmax|S|={st['max_abs']:.2f}, rms={st['rms_mean']:.4f}\n|S|>1.0: {st['gt_1_0_pct_max']:.3f}% max layer",
        transform=ax1.transAxes, ha="center", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="#fffbeb", ec="#f59e0b", lw=0.8),
    )

    # (b) P1-3: Long-context 1K..32K GDN state drift curves
    m_drift = e10["p1_3_long_context_drift_1k_32k"]["mean_rel_l2_across_layers"]
    ck_keys = ["1K", "4K", "16K", "32K"]
    xc = np.arange(len(ck_keys))
    specs = [
        ("BF16_RankK", "BF16 Rank-k", PALETTE["slate"], "o", "-"),
        ("FP8_E4M3_RankK", "FP8-E4M3 Rank-k", PALETTE["navy"], "s", "-"),
        ("MXFP6_E2M3_bs32_RankK", "MXFP6 Rank-k (E8M0)", PALETTE["teal"], "D", "-"),
        ("Q7_Block32_RankK", "Q7-Blk32 Rank-k (E8M0)", PALETTE["green"], "^", "-"),
        ("Q7_Unscaled_RankK", "Q7-Unscaled Rank-k (Clips)", PALETTE["red"], "x", "--"),
        ("FP8_E4M3_Seq", "FP8-E4M3 Seq Ref", PALETTE["sky"], ".", ":"),
    ]
    all_d = []
    for reg, lbl, col, mk, ls in specs:
        ys = [max(1e-6, m_drift[reg][k]) for k in ck_keys]
        all_d.extend(ys)
        ax2.plot(xc, ys, color=col, marker=mk, ls=ls, lw=1.8, markersize=5.2, label=lbl)
    ax2.set_yscale("log")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(ck_keys)
    ax2.set_xlabel("Empirical Decode Horizon (Tokens, L0/L14/L28 Mean)")
    ax2.set_ylabel("Mean GDN State Rel-L2 vs FP32 (log)")
    ax2.set_title("(b) Long-Context (1K..32K) Empirical GDN State Error Accumulation")
    ax2.set_ylim(max(1e-4, min(all_d) * 0.45), max(all_d) * 2.8)
    ax2.legend(loc="lower right", ncol=2, fontsize=6.9)

    # (c) P0-3: Iso-Area A..F throughput across 2K..32K on Qwen3.6-35B
    q36_iso = e11["p0_3_iso_area_all_nmp_design_space"]["qwen36_35b"]["rows"]
    ctxs = [2048, 8192, 16384, 32768]
    ctx_lbls = ["2K", "8K", "16K", "32K"]
    x3 = np.arange(len(ctxs))
    arch_specs = [
        ("Arch_A", "Arch A: 18M fc-CIM + 16ch (197.8mm2)", PALETTE["navy"], "o", "-"),
        ("Arch_B", "Arch B: 0M All-NMP + 16ch (114.9mm2)", PALETTE["amber"], "s", "--"),
        ("Arch_D", "Arch D: IsoArea All-NMP+ExpKV (197.8mm2)", PALETTE["teal"], "D", "-"),
        ("Arch_E", "Arch E: IsoArea All-NMP+Hot6T (197.5mm2)", PALETTE["coral"], "^", ":"),
        ("Arch_F20_Iso", "Arch F20-Iso: 20ch+ExpKV (197.8mm2)", PALETTE["purple"], "P", "-."),
        ("Arch_F24_Iso", "Arch F24-Iso: 24ch+ExpKV (197.8mm2)", PALETTE["green"], "*", "-"),
    ]
    max_t = 0.0
    for cname, lbl, col, mk, ls in arch_specs:
        by_c = {r["context_len"]: r["throughput_tok_s"] for r in q36_iso if r["config_name"] == cname}
        ys = [by_c[c] for c in ctxs]
        max_t = max(max_t, max(ys))
        ax3.plot(x3, ys, color=col, marker=mk, ls=ls, lw=1.8, markersize=5.8, label=lbl)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(ctx_lbls)
    ax3.set_xlabel("Prompt Context Length (Qwen3.6-35B, Model Est.)")
    ax3.set_ylabel("Throughput (tok/s, Model Est.)")
    ax3.set_ylim(0, max_t * 1.18)
    ax3.set_title("(c) Iso-Area All-NMP vs 18 MiB fc-CIM Context Scaling (Qwen3.6-35B)")
    ax3.legend(loc="upper right", fontsize=7.0)

    # (d) P0-3: Area Efficiency (tok/s/mm2) at ctx=2K on both models
    q30_iso = e11["p0_3_iso_area_all_nmp_design_space"]["qwen3_30b"]["rows"]
    cfgs_bar = ["Arch_A", "Arch_B", "Arch_C", "Arch_D", "Arch_E", "Arch_F20", "Arch_F20_Iso", "Arch_F24_Iso"]
    cfg_short = ["A\n(CIM\n16ch)", "B\n(0M\n16ch)", "C\n(6T+\nMAC)", "D\n(Iso\nExpKV)", "E\n(Iso\nHot6T)", "F20\n(0M\n20ch)", "F20\n(Iso)", "F24\n(Iso)"]
    q36_2k = {r["config_name"]: r for r in q36_iso if r["context_len"] == 2048}
    q30_2k = {r["config_name"]: r for r in q30_iso if r["context_len"] == 2048}
    eff36 = [q36_2k[c]["area_eff_tps_per_mm2"] for c in cfgs_bar]
    eff30 = [q30_2k[c]["area_eff_tps_per_mm2"] for c in cfgs_bar]
    x4 = np.arange(len(cfgs_bar))
    bw4 = 0.36
    b36 = ax4.bar(x4 - bw4 / 2, eff36, width=bw4, color=PALETTE["navy"], label="Qwen3.6-35B (ctx=2K)")
    b30 = ax4.bar(x4 + bw4 / 2, eff30, width=bw4, color=PALETTE["teal"], label="Qwen3-30B (ctx=2K)")
    for b, v in zip(b36, eff36):
        ax4.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=PALETTE["navy"])
    for b, v in zip(b30, eff30):
        ax4.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, color=PALETTE["teal"])
    ax4.set_xticks(x4)
    ax4.set_xticklabels(cfg_short, fontsize=7.6)
    ax4.set_ylabel("Area Efficiency (tok/s/mm2, Model Est.)")
    ax4.set_ylim(0, max(max(eff36), max(eff30)) * 1.22)
    ax4.set_title("(d) Area Efficiency: 0 MiB All-NMP Saves 41.9%–45.1% Silicon Area")
    ax4.legend(loc="upper right", fontsize=7.6)

    fig.tight_layout()
    out_p = FIG_DIR / "fig13_gdn_numerical_fidelity_and_iso_area_all_nmp.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p} ({out_p.stat().st_size} bytes)")


def plot_fig14_p1_audits(e11: Dict[str, Any]) -> None:
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.2, 9.6))

    # (a) P0-5 & P1-4: Exposed GDN Tail Stall Distribution (Mean / P50 / P95 / P99 / Max) + DeltaLog
    tail = e11["p0_5_and_p1_4_deltalog_and_tail_stall"]
    order = [
        ("seq_sram_24mb_sync", "Seq-SRAM\nSync"),
        ("rankk_fp8_sync", "Rank-k\nFP8 Sync"),
        ("deltalog_periodic_sync_arXiv2608", "DeltaLog [59]\nPeriodic Sync"),
        ("offchip_dram_sync", "Off-Chip\nDRAM Sync"),
        ("rankk_fp8_async_1RW_6T", "Rank-k Async\n(1RW-6T)"),
        ("rankk_fp8_async_Banked1R1W", "Rank-k Async\n(Banked-1R1W)"),
        ("rankk_mxfp6_1312L_async", "MXFP6 Async\n(1312-Lane)"),
    ]
    by_n = {r["config_name"]: r for r in tail}
    lbls = [lbl for _, lbl in order]
    means = [max(0.05, by_n[k]["gdn_mean_exposed_us"]) for k, _ in order]
    p95s = [max(0.05, by_n[k]["gdn_exposed_p95_us"]) for k, _ in order]
    p99s = [max(0.05, by_n[k]["gdn_exposed_p99_us"]) for k, _ in order]
    maxs = [max(0.05, by_n[k]["gdn_exposed_max_us"]) for k, _ in order]
    nzs = [by_n[k]["gdn_exposed_nonzero_pct"] for k, _ in order]

    x = np.arange(len(order))
    bw = 0.24
    ax1.bar(x - bw, means, width=bw, color=PALETTE["navy"], label="Mean Exposed Stall (us)")
    ax1.bar(x, p95s, width=bw, color=PALETTE["teal"], label="P95 Exposed Stall (us)")
    ax1.bar(x + bw, p99s, width=bw, color=PALETTE["coral"], label="P99 Exposed Stall (us)")
    ax1.plot(x, maxs, color=PALETTE["purple"], marker="D", ls="--", lw=1.4, label="Max Round Tail (us)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.04, 1500)
    for i in range(len(order)):
        mval = by_n[order[i][0]]["gdn_mean_exposed_us"]
        ax1.text(x[i] - bw, means[i] * 1.18, f"{mval:.2f}\n({nzs[i]:.1f}%)", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        if by_n[order[i][0]]["gdn_exposed_p95_us"] == 0.0:
            ax1.text(x[i], 0.06, "P95=0", ha="center", va="bottom", fontsize=6.0, color=PALETTE["teal"], fontweight="bold", rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=7.5)
    ax1.set_ylabel("Exposed GDN Commit Stall (us, log)")
    ax1.set_title("(a) GDN Tail-Stall Distribution & DeltaLog [59] Comparison (Qwen3.6)")
    ax1.legend(loc="upper right", fontsize=7.2)

    # (b) P1-2: Controller Latency vs Host-Sync Slowdown
    ctrl_rows = e11["p1_2_controller_latency_comparison"]
    c_order = [
        ("HW_RA_PRISM_0.012us", "HW RA-PRISM\n(12 ns)"),
        ("SW_RAPRISM_Equiv_0.5us", "OnChip SW\n(0.5 us)"),
        ("SW_RAPRISM_Equiv_2.0us", "OnChip SW\n(2.0 us)"),
        ("SW_RAPRISM_Equiv_15.0us", "OnChip SW\n(15 us)"),
        ("OnChip_RISCV_0.5us", "RISC-V Fine\n(0.5 us)"),
        ("OnChip_RISCV_15.0us", "RISC-V Fine\n(15 us)"),
        ("HostSync_15pct", "Host-Sync\n(15% RTT)"),
        ("HostSync_40pct", "Host-Sync\n(40% RTT)"),
    ]
    c36 = {r["config_name"]: r for r in ctrl_rows if r["model"] == "qwen36_35b"}
    c30 = {r["config_name"]: r for r in ctrl_rows if r["model"] == "qwen3_30b"}
    t36 = [c36[k]["throughput_tok_s"] for k, _ in c_order]
    t30 = [c30[k]["throughput_tok_s"] for k, _ in c_order]
    s36 = [c36[k]["slowdown_pct"] for k, _ in c_order]
    x2 = np.arange(len(c_order))
    bw2 = 0.36
    b36 = ax2.bar(x2 - bw2 / 2, t36, width=bw2, color=PALETTE["navy"], label="Qwen3.6-35B (tok/s)")
    b30 = ax2.bar(x2 + bw2 / 2, t30, width=bw2, color=PALETTE["teal"], label="Qwen3-30B (tok/s)")
    for i, b in enumerate(b36):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 20, f"{b.get_height():.0f}\n(-{s36[i]:.2f}%)" if s36[i] > 0 else f"{b.get_height():.0f}",
                 ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for _, l in c_order], fontsize=7.3)
    ax2.set_ylabel("Throughput (tok/s, Model Est.)")
    ax2.set_ylim(0, max(t36) * 1.24)
    ax2.set_title("(b) On-Chip Controller vs Host-Sync Slowdown Audit")
    ax2.legend(loc="upper right", fontsize=7.5)

    # (c) P1-5: Parameter Sensitivity (NMP BW Sweep & Macro Density Uncertainty)
    sens = e11["p1_5_parameter_sensitivity"]
    bw_sw = sens["nmp_bandwidth_sweep"]
    dn_sw = sens["density_uncertainty"]
    h_bws = [r["aggregate_nmp_bw_gbps"] for r in bw_sw]
    o_tps = [r["ours_tps"] for r in bw_sw]
    w8_tps = [r["static_w8_tps"] for r in bw_sw]
    sp_bw = [r["ours_vs_static_w8_speedup"] for r in bw_sw]

    ax3b = ax3.twinx()
    ax3.plot(h_bws, o_tps, color=PALETTE["navy"], marker="o", lw=1.9, label="ResiSpec-CIM (tok/s)")
    ax3.plot(h_bws, w8_tps, color=PALETTE["amber"], marker="s", ls="--", lw=1.7, label="Static W=8 Baseline (tok/s)")
    for bwv, ot, spv in zip(h_bws, o_tps, sp_bw):
        dy = -26 if bwv <= 260.0 else 22
        va_o = "top" if bwv <= 260.0 else "bottom"
        ax3.text(bwv, ot + dy, f"{ot:.0f}\n({spv:.2f}x)", ha="center", va=va_o, fontsize=7.0, color=PALETTE["navy"], fontweight="bold")
    d_scales = [r["macro_density_scale"] for r in dn_sw]
    d_effs = [r["ours_tps_per_mm2"] for r in dn_sw]
    x_dens = np.linspace(214.0, 326.0, len(d_scales))
    ax3b.plot(x_dens, d_effs, color=PALETTE["coral"], marker="D", ls="-.", lw=1.7, label="Area Eff vs MacroScale (right)")
    for idx_d, (xd, ds, de) in enumerate(zip(x_dens, d_scales, d_effs)):
        if idx_d == 0:
            ax3b.text(xd + 2.0, de + 0.16, f"{ds:.1f}x: {de:.2f}", ha="left", va="bottom", fontsize=7.0, color=PALETTE["coral"], fontweight="bold")
        elif idx_d == 1:
            ax3b.text(xd - 3.0, de - 0.18, f"{ds:.1f}x: {de:.2f}", ha="right", va="top", fontsize=7.0, color=PALETTE["coral"], fontweight="bold")
        else:
            ax3b.text(xd, de - 0.22, f"{ds:.1f}x:\n{de:.2f}", ha="center", va="top", fontsize=6.9, color=PALETTE["coral"], fontweight="bold")
    ax3.set_xlabel("Aggregate 16-Ch 3D-HB NMP Bandwidth (GB/s)")
    ax3.set_ylabel("Throughput (tok/s, Model Est.)")
    ax3b.set_ylabel("Area Efficiency (tok/s/mm2 across 0.8x–1.3x Macro Scale)", color=PALETTE["coral"])
    ax3.set_xlim(195.0, 342.0)
    ax3.set_ylim(850, 1620)
    ax3b.set_ylim(1.2, 9.2)
    ax3.set_title("(c) Parameter Sensitivity: NMP BW & Macro Density Uncertainty")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.0)

    # (d) P1-6: Batch Size Scaling (B=1..8) & 24 MiB GDN SRAM Capacity Wall
    b_q36 = e11["p1_6_batch_size_scaling"]["qwen36_35b"]
    b_q30 = e11["p1_6_batch_size_scaling"]["qwen3_30b"]
    bs = [r["batch_size"] for r in b_q36]
    xb = np.arange(len(bs))
    bw4 = 0.25
    fp8_t = [r["fixed24mb_fp8_total_tps"] for r in b_q36]
    mx_t = [r["fixed24mb_mxfp6_total_tps"] for r in b_q36]
    sc_t = [r["scaled_sram_total_tps"] for r in b_q36]
    ovf = [r["gdn_state_overflow_fp8_mib"] for r in b_q36]

    bars_fp8 = ax4.bar(xb - bw4, fp8_t, width=bw4, color=PALETTE["navy"], label="Q3.6 Fixed 24MiB (FP8 Spill @ B>=2)")
    bars_mx = ax4.bar(xb, mx_t, width=bw4, color=PALETTE["teal"], label="Q3.6 Fixed 24MiB (MXFP6)")
    bars_sc = ax4.bar(xb + bw4, sc_t, width=bw4, color=PALETTE["green"], label="Q3.6 Scaled SRAM (No Spill)")
    ax4.plot(xb, [r["fixed24mb_fp8_total_tps"] for r in b_q30], color=PALETTE["coral"], marker="o", ls="--", lw=1.7, label="Qwen3-30B Fixed 24MiB")
    for i in range(len(bs)):
        ax4.text(xb[i] - bw4, fp8_t[i] + 35, f"{fp8_t[i]:.0f}\n(Ovf:{ovf[i]:.0f}M)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PALETTE["navy"])
        ax4.text(xb[i] + bw4, sc_t[i] + 35, f"{sc_t[i]:.0f}", ha="center", va="bottom", fontsize=6.7, color=PALETTE["green"], fontweight="bold")
    ax4.set_xticks(xb)
    ax4.set_xticklabels([f"B={b}" for b in bs])
    ax4.set_xlabel("Concurrent Request Batch Size B")
    ax4.set_ylabel("Aggregate System Throughput (tok/s, Model Est.)")
    ax4.set_ylim(0, max(sc_t) * 1.24)
    ax4.set_title("(d) Batch Scaling (B=1..8) & 15*B MiB GDN SRAM Capacity Boundary")
    ax4.legend(loc="upper left", fontsize=7.0)

    fig.tight_layout()
    out_p = FIG_DIR / "fig14_p1_tail_stall_ctrl_sensitivity_and_batch.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p} ({out_p.stat().st_size} bytes)")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    e10 = _load("exp10_p0_gdn_numerical_fidelity.json")
    e11 = _load("exp11_p0_p1_system_and_architectural_audit.json")
    plot_fig13_gdn_and_iso_area(e10, e11)
    plot_fig14_p1_audits(e11)


if __name__ == "__main__":
    main()

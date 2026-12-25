"""CPU-only, standalone chip-paper figures. Optional positional figure numbers."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator
import numpy as np
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/paper_figures_candidates/codex_vB"
HW = ROOT / "results/v50_hw"
RED, BLUE, GOLD, GREEN = "#D9381E", "#1D4ED8", "#E49B05", "#008775"
INK = "#000000"
COL = [RED, BLUE, GREEN, GOLD, "#7629A0", "#303848"]
FILL = ["#BAD5FC", "#FFE19A", "#AFE3CF", "#E0D3FC"]
HATCH = ["///", "\\\\", "xx", ".."]
MODELS = ["Qwen3.6-35B", "Qwen3-30B"]
TPS = "Throughput (tok/s)"
plt.rcParams.update(
    {
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.edgecolor": INK,
        "axes.linewidth": 1.05,
        "axes.axisbelow": True,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.titlepad": 9,
        "axes.titlesize": 12,
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 9,
        "hatch.linewidth": 0.48,
        "legend.fontsize": 8.3,
        "legend.edgecolor": INK,
        "legend.fancybox": False,
        "legend.framealpha": 1,
        "legend.columnspacing": 1,
    }
)


def read(path):
    return json.loads(path.read_text())


def exp(i):
    (path,) = (ROOT / "results/v50").glob(f"exp{i}_*.json")
    return read(path)


def col(rows, key):
    return np.array([r[key] for r in rows])


def ordered(rows, names):
    index = {r["config_name"]: r for r in rows}
    return [index[n] for n in names]


def panels(n=3, width=14, height=None, ratios=None):
    rows = 2 if n == 4 else 1
    fig, axes = plt.subplots(
        rows,
        n // rows,
        figsize=(width, height or 4.1 * rows),
        width_ratios=ratios,
        layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.09, h_pad=0.09, hspace=0.08, wspace=0.025)
    for ax in axes.flat:
        ax.grid(axis="y", color="#D1D5DB", ls=":", lw=0.55, zorder=0)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    return fig, axes.flat


def save(fig, n):
    (path,) = (ROOT / "docs/paper_figures_v50").glob(f"fig{n}_*.png")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for ext in ["png", "pdf"]:
        fig.savefig(
            OUT / f"{path.stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.07
        )
    plt.close(fig)
    print(path.stem, flush=True)


def title(a, text, y="", x=""):
    a.set(title=text, ylabel=y, xlabel=x)


def tag(a, text, y=0.94, x=0.5):
    a.text(
        x,
        y,
        text,
        transform=a.transAxes,
        ha="center",
        va="center",
        weight="bold",
        fontsize=9,
        zorder=10,
        bbox=dict(fc="#FFF1A8", ec=INK, lw=0.8, pad=3),
    )


def gain(a, x, end, base, value):
    a.plot([x, end], [base] * 2, "--", color=INK, lw=1, zorder=4)
    a.annotate(
        "",
        (end, value),
        (end, base),
        zorder=5,
        arrowprops=dict(
            arrowstyle="simple",
            fc="#FFDB00",
            ec=INK,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=12,
            lw=0.8,
        ),
    )


def line(a, x, y, i, label, **kw):
    a.plot(
        x,
        y,
        label=label,
        color=COL[i],
        lw=1.65,
        marker="osD^vP"[i],
        ms=4.8,
        ls=["-", "--", "-.", ":", "-", "--"][i],
        **kw,
    )


def bar(a, x, y, style=0, width=0.61, **kw):
    color, hatch = (FILL[style], HATCH[style]) if style >= 0 else (COL[-style - 1], "")
    return a.bar(
        x, y, width, color=color, hatch=hatch, edgecolor=INK, linewidth=0.8, **kw
    )


def ticks(a, labels, rotation=0):
    a.set_xticks(
        range(len(labels)),
        labels,
        rotation=rotation,
        ha="right" if rotation else "center",
    )


def bars(a, labels, values, styles, fmt=".1f", head=1.3, rotation=0):
    for i, (v, s) in enumerate(zip(values, styles)):
        b = bar(a, i, v, s)
        if fmt:
            a.bar_label(
                b, labels=[format(v, fmt)], padding=4, weight="bold", fontsize=8
            )
    ticks(a, labels, rotation)
    a.set_ylim(0, max(values) * head)


def groups(a, labels, series, names, styles, head=1.35, fmt=None, ncol=2):
    w = 0.78 / len(series)
    for i, (v, name, style) in enumerate(zip(series, names, styles)):
        b = bar(
            a,
            np.arange(len(v)) + (i - (len(series) - 1) / 2) * w,
            v,
            style,
            w,
            label=name,
        )
        if fmt:
            a.bar_label(
                b,
                labels=[format(z, fmt) for z in v],
                padding=3 + 9 * (i % 2),
                fontsize=7.6,
                weight="bold",
            )
    ticks(a, labels)
    a.set_ylim(0, np.max(series) * head)
    a.legend(loc="upper center", ncol=ncol)


def stack(a, labels, values, names, styles, head=1.38):
    total = np.zeros(len(labels))
    for v, name, s in zip(values, names, styles):
        bar(a, np.arange(len(labels)), v, s, bottom=total, label=name)
        total += v
    ticks(a, labels)
    a.set_ylim(0, max(total) * head)
    a.legend(loc="upper center", ncol=2)
    return total


def fig2():
    d = exp(1)
    fig, (a, b, c) = panels(ratios=[1, 1, 1.2])
    p = d["gdn_physics_exact"]
    fp = p["fp8_single_state_mib"]
    totals = stack(
        a,
        ["FP8", "MXFP6", "Dual bank"],
        [
            [fp, p["mxfp6_single_state_mib"], 2 * fp],
            [p["deltalog_fifo_mib"]] * 3,
            [p["fp8_24mb_hybrid_kv_mib"], p["mxfp6_24mb_hybrid_kv_mib"], 0],
        ],
        ["GDN state", "Delta log", "KV cache"],
        [0, -1, 1],
    )
    a.axhline(24, ls="--", color=INK, lw=1)
    for i, v in enumerate(totals):
        a.text(i, v + 1, f"{v:.2f}", ha="center", weight="bold")
    title(a, "(a) 6T SRAM partition", "Capacity (MiB)")
    for i, (key, name) in enumerate(
        zip(
            [
                "rankk_mxfp6_24mb_async",
                "rankk_fp8_24mb_sync",
                "offchip_dram",
                "seq_sram_24mb",
            ],
            ["MXFP6 async", "FP8 sync", "DRAM", "Sequential"],
        )
    ):
        r = d["partial_accept_k_sweep"][key]
        line(b, col(r, "k_acc"), col(r, "exposed_commit_us"), i, name)
    b.legend(loc="upper left")
    b.set_xticks([1, 4, 8, 9, 12, 16])
    title(
        b, "(b) Partial acceptance", "Exposed latency (µs)", "Accepted tokens per block"
    )
    keys = [
        "offchip_dram",
        "seq_sram_24mb",
        "rankk_fp8_24mb_sync",
        "rankk_fp8_dual33mb_sync",
        "rankk_fp8_24mb_async",
        "rankk_mxfp6_24mb_async",
    ]
    v = col(
        ordered(d["e2e_gdn_commit_modes_q36"], ["GDN-" + k for k in keys]),
        "throughput_tok_s",
    )
    # Use a dot plot to resolve the narrow spread without truncating bars.
    for i, y in enumerate(v):
        c.scatter(i, y, c=[*FILL, RED, BLUE][i], s=84, edgecolors=INK, zorder=6)
        c.text(i, y + 4, f"{y:.1f}", ha="center", fontsize=8.5, weight="bold")
    ticks(
        c, ["DRAM", "Seq-24M", "FP8\nsync", "Dual\nsync", "FP8\nasync", "MXFP6\nasync"]
    )
    c.set(xlim=(-0.55, 5.55), ylim=(1275, 1370))
    gain(c, 1, 4, v[1], v[4] - 2)
    tag(c, f"FP8 async   +{v[4] - v[1]:.1f} tok/s vs Seq-24M")
    title(c, "(c) Qwen3.6 commit modes", "Estimated throughput (tok/s)")
    save(fig, 2)


def fig3():
    d = exp(2)
    fig, (a, b, c) = panels()
    for i, (key, name) in enumerate(zip(["qwen36_35b", "qwen3_30b"], MODELS)):
        r = d["moe_routing_skew_3models"][key]
        v = np.array(r["per_layer_top25pct_mass"]) * 100
        line(
            a, np.linspace(0, 1, len(v)), v, i, f"{name}   {v.mean():.1f}%", markevery=4
        )
    a.axhline(25, color=INK, ls="--", lw=1, label="Uniform routing")
    a.set_ylim(20, 100)
    a.legend(loc="upper right")
    title(
        a,
        "(a) Expert locality",
        "Top-quartile routing mass (%)",
        "Normalized decoder depth",
    )
    p = d["w4a8_probe_heldout_metrics"]
    v = [
        [
            100 * p[k]["test_top8_recall_" + j + q]
            for k in ["qwen36_35b", "qwen3_30b_a3b"]
            for j in ["", "j1_"]
        ]
        for q in ["w4a8", "fp16"]
    ]
    groups(
        b,
        ["Q3.6\ncurrent", "Q3.6\nnext", "Q3-30B\ncurrent", "Q3-30B\nnext"],
        v,
        ["W4A8", "IEEE half"],
        [-2, 1],
        fmt=".1f",
    )
    title(b, "(b) Held-out probe fidelity", "Top-8 recall (%)")
    v = [
        [
            r["mean_max_bank_depth"]
            for r in d["bank_conflict_and_spill_ablation"]
            if r["config_name"].startswith(k + ":") and "50%" not in r["policy_label"]
        ]
        for k in ("q36", "q30")
    ]
    groups(
        c, ["Modulo", "Graph", "Po2\n25%", "Po2 +\nspill 2"], v, MODELS, [-2, 1], 1.55
    )
    gain(c, -0.195, 2.805, v[0][0], v[0][-1])
    tag(c, f"Q3.6   {100 * (v[0][-1] / v[0][0] - 1):.1f}% conflict depth", 0.78)
    title(c, "(c) Cold-bank contention", "Mean peak bank depth")
    save(fig, 3)


def fig4():
    rtl = read(ROOT / "docs/evidence_v50.json")["dual_rtl_yosys_500mhz"]
    st = rtl["ra_prism_v5_ctrl"]["stage_ltp_levels"]
    g = rtl["gdn_rankk_commit_v5_1slice_ctrl"]
    fig, (a, b, c) = panels()
    vals = [
        st[k + "_v5"]
        for k in [
            "tier_depth_stage1",
            "tier_cost_stage2",
            "tier_surplus_stage3",
            "congestion_tiebreak_unit",
        ]
    ]
    vals += [
        g["ltp_gate_levels_reg2reg"],
        g["stage_ltp_levels"]["gdn_rankk_replay_mac16_v5"],
    ]
    bars(
        a,
        ["Depth", "Cost", "Surplus", "Tie\nbreak", "GDN\nctrl", "MAC16"],
        vals,
        [0, 1, 2, 3, -1, -2],
        "g",
    )
    a.plot([0.38, 5.5], [112, 112], color=RED, ls="--", label="500 MHz proxy limit")
    a.set_ylim(0, 150)
    a.legend()
    title(a, "(a) Yosys path depth", "Register-to-register levels")
    d = exp(4)["uq816_vs_uq88_deadzone_proof"]
    for i, key in enumerate(["uQ8_16", "uQ8_8", "fp64"]):
        r = d[key + "_trajectory"]
        line(
            b,
            col(r, "step"),
            col(r, "lambda_q8"),
            i,
            key.replace("_", "."),
            markevery=max(1, len(r) // 9),
        )
    b.axhline(d["load"]["exact_fixed_point_q8"], ls=":", color=INK)
    b.legend(loc="lower right")
    title(b, "(b) Accumulator convergence", "Dual multiplier (Q8 units)", "Update step")
    r = exp(8)["multipass_q7_error_sweep_k1_16"]
    for i, k in enumerate(["max", "mean"]):
        line(c, col(r, "k_acc"), col(r, k + "_q7_lsb_err"), i, k.capitalize())
    c.legend()
    title(c, "(c) Multipass replay", "Q7 error (LSB)", "Accepted tokens per block")
    save(fig, 4)


def fig5():
    data = exp(3)
    fig, axes = panels(2, 12, 4.7)
    for i, (a, key) in enumerate(zip(axes, ["qwen36_35b_a3b", "qwen3_30b_a3b"])):
        rows = data[key]["configs"]

        def point(fragment):
            (r,) = [r for r in rows if fragment in r["config_name"]]
            return r["energy_per_tok_mj"], r["throughput_tok_s"]

        e, t = point("-Lat (FP8")
        u, v = point("B1+")
        # Pareto envelope restricted to the three same-hardware objectives.
        frontier = sorted(point("-" + k + " (FP8") for k in ["Energy", "EDP", "Lat"])
        a.plot(*zip(*frontier), ls="--", lw=2, color=RED, zorder=4)
        gain(a, u, e, v, t - 10)
        for j, (k, label, m) in enumerate(
            [
                ("B1:", "AR", "s"),
                ("B1+", "AR-Fair", "X"),
                ("S1:", "Serial", "v"),
                ("B4a++", "W8", "P"),
                ("B4*", "Static W*", "^"),
                ("B7:", "Fine PRISM", ">"),
                ("32MB-DB", "32M DB", "*"),
                ("7nm-320", "320M", "D"),
                ("-Energy (", "Energy", "p"),
                ("-EDP (", "EDP", "h"),
                ("-Lat (FP8", "This Work", "o"),
            ]
        ):
            x, y = point(k)
            color = FILL[j % 4] if j < 6 else BLUE if j < 8 else RED
            a.scatter(
                x,
                y,
                s=70,
                marker=m,
                c=color,
                edgecolors=INK,
                lw=0.75,
                label=label,
                zorder=5,
            )
            if j in (0, 1, 2, 7, 10):
                dx, dy = {0: (0, -16), 1: (0, 9), 2: (0, -16), 7: (25, 5), 10: (39, 8)}[
                    j
                ]
                a.annotate(
                    label,
                    (x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="center",
                    weight="bold",
                    fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", lw=0.7) if dx else None,
                )
        a.margins(x=0.13, y=0.21)
        tag(a, f"{t / v:.2f}× speedup,  {100 * (e / u - 1):.1f}% energy vs AR-Fair")
        title(
            a,
            f"({'ab'[i]}) {MODELS[i]}   /   " + ["DFlash-6L", "DFlash2-5L"][i],
            "Estimated throughput (tok/s)",
            "Energy (mJ/token)",
        )
        # Magnify the closely spaced operating points in the same-pool frontier.
        z = a.inset_axes(
            [0.32, 0.09, 0.41, 0.30] if i == 0 else [0.58, 0.46, 0.38, 0.30]
        )
        z.plot(*zip(*frontier), "o--", color=RED, mec=INK, ms=5)
        z.tick_params(labelsize=7)
        z.margins(0.2, 0.23)
        z.set_title("18 MiB Pareto frontier", fontsize=8.5, pad=3)
        for (x, y), name in zip(frontier, ["Energy", "EDP", "Lat."]):
            z.annotate(
                name,
                (x, y),
                xytext=(
                    {
                        "Lat.": (-7, 2),
                        "EDP": (-18, 2) if i == 0 else (-4, -17),
                        "Energy": (8, -4),
                    }[name]
                ),
                textcoords="offset points",
                fontsize=7,
                ha="right" if name != "Energy" else "left",
            )
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=6)
    save(fig, 5)


def fig6():
    fig, (a, b) = panels(2, 15, 4.7, [1.65, 1])
    v = col(exp(4)["waterfall_16step_q36"], "throughput_tok_s")
    labels = [
        "AR",
        "AR-Fair",
        "12.5M serial",
        "12.5M DB",
        "18M W8",
        "+Probe",
        "+Seq GDN",
        "+Rank-k sync",
        "+Async",
        "+Po2",
        "+Spill 2",
        "+uQ8.8",
        "This Work",
        "+MXFP6",
        "32M DB",
        "7nm 320M",
    ]
    bars(a, labels, v, [0, 1, 2, 3] * 3 + [-1, -2, 0, 1], ".0f", 1.22, 43)
    gain(a, 0, 11.51, v[0], v[12])
    tag(a, f"This Work   {v[12] / v[0]:.2f}× vs AR")
    title(a, "(a) Incremental design changes   /   Qwen3.6", TPS)
    w = exp(6)["width_histograms_q36"]
    tiers = sorted(map(int, w["ours_lat_overall"]))
    series, names = [], []
    for k, name in zip(["lat", "edp", "energy"], ["Latency", "EDP", "Energy"]):
        h = w["ours_" + k + "_overall"]
        dist = np.array([h[str(t)] for t in tiers]) / sum(h.values())
        series.append(100 * dist)
        names.append(f"{name}   mean {dist @ tiers:.2f}")
    groups(b, tiers, series, names, [-1, 0, 1], 1.21, ncol=1)
    b.legend(loc="upper right")
    title(b, "(b) Verification policy", "Rounds (%)", "Verification width")
    save(fig, 6)


def fig7():
    fig, (a, b) = panels(2, 12, 5.4, [1.45, 1])
    ledger = exp(4)["negative_falsification_ledger_16items"]
    labels = [
        "Static tree",
        "Pivot tree",
        "No PAVA",
        "No entropy weighting",
        "LRU reload",
        "uQ8.8",
        "Host sync",
        "Ideal FP64",
        "Off-chip GDN",
        "Sequential GDN",
        "Dual bank",
        "Async MXFP6",
        "No probe",
        "Approx. tie break",
        "Serial [BW-BOUND]",
        "512 GB/s [BW-BOUND]",
    ]
    a.axvline(1, color=INK, ls="--", lw=1)
    for i, r in enumerate(ledger):
        x = r["speedup_vs_ref"]
        lo, hi = r["speedup_ci95"]
        color = RED if hi < 1 else BLUE
        a.errorbar(
            x, i, xerr=[[x - lo], [hi - x]], fmt="o", ms=5, color=color, capsize=3
        )
        a.text(
            1.055, i, f"{x:.4f}×", va="center", fontsize=8, color=color, weight="bold"
        )
    a.set_yticks(range(len(labels)), labels)
    a.set_xlim(-0.03, 1.24)
    a.invert_yaxis()
    title(
        a, "(a) Ablations and alternatives", "", "Relative throughput (×) with 95% CI"
    )
    s = exp(3)["seed51_holdout_validation_q36"]
    for j, key in enumerate(["speedup_vs_b4pp", "speedup_vs_wstar"]):
        r = s[key]
        b.vlines(j, r["min"], r["max"], color=INK)
        b.vlines(j, r["p5"], r["p95"], lw=15, color=COL[j])
        b.plot(j, r["median"], "D", mec=INK, mfc="white")
        for k in ["min", "median", "max"]:
            b.text(j + 0.12, r[k], f"{k}  {r[k]:.3f}", va="center", fontsize=8)
    ticks(b, ["vs Static W8", "vs Static W*"])
    b.set(xlim=(-0.42, 1.77), ylim=(1, 1.31))
    tag(b, f"Mean energy savings vs W8   {s['energy_red_pct_vs_b4pp']['mean']:.1f}%")
    title(
        b,
        f"(b) {s['n_splits']} held-out splits",
        "Speedup (×)",
        "Thick range = 5th–95th percentile",
    )
    save(fig, 7)


def fig8():
    d = exp(5)
    fig, (a, b, c, f) = panels(4, 12)
    for ax, key, field, ys, names in [
        (
            a,
            "physical_capacity_sweep",
            "weight_pool_mib",
            ["nmp_draft", "db_256gbs", "db_64gbs"],
            ["NMP draft", "DB 256 GB/s", "DB 64 GB/s"],
        ),
        (
            b,
            "bandwidth_loading_mode_sweep",
            "stream_bw_gbps",
            ["nmp_draft", "prefetch", "double_buffer", "serial"],
            ["NMP draft", "Prefetch", "Double buffer", "Serial"],
        ),
        (
            c,
            "context_length_scaling",
            "context_len",
            ["mxfp6_rankk_24mb", "fp8_rankk_24mb", "offchip_dram"],
            ["MXFP6", "FP8", "DRAM"],
        ),
    ]:
        r = d[key]
        x = col(r, field)
        for i, (y, name) in enumerate(zip(ys, names)):
            line(ax, range(len(x)), col(r, y + "_tps"), i, name)
        ticks(ax, [f"{v:g}" if ax != c else f"{v // 1024}K" for v in x])
        ax.set_ylim(0, ax.get_ylim()[1] * (1.27 if ax == b else 1.14))
        ax.legend(loc="upper center", ncol=len(names))
        if ax == b:
            wall = float(
                exp(4)["negative_falsification_ledger_16items"][-1]["verdict"]
                .split("(")[1]
                .split()[0]
            )
            ax.axvline(np.interp(wall, x, np.arange(len(x))), ls="--", lw=1, color=INK)
            tag(ax, f"{wall:g} GB/s CIM write wall", 0.82)
    title(a, "(a) Weight capacity", TPS, "CIM weight pool (MiB)")
    title(b, "(b) Loading mode at 18 MiB", TPS, "Stream bandwidth (GB/s)")
    title(c, "(c) Context scaling", TPS, "Prompt length (tokens)")
    for i, bw in enumerate([24, 16, 12]):
        r = [z for z in d["nmp_channel_bw_sweep"] if z["hb_bw_per_ch_gbps"] == bw]
        line(f, col(r, "nmp_channels"), col(r, "tps"), i, f"{bw} GB/s/ch")
    f.legend(loc="upper left")
    f.set_xticks(col(r, "nmp_channels"))
    title(f, "(d) NMP channel scaling", TPS, "Active channels")
    save(fig, 8)


def fig9():
    d = exp(6)
    fig, (a, b, c) = panels(width=15)
    ap = d["area_profiles_physical"]
    area = [
        ap[k]
        for k in [
            "s1_q36_12p5mb_28nm",
            "p1_q30_18mb_28nm_pureattn",
            "p1_q36_18mb_28nm",
            "p2_q36_32mb_28nm",
            "p3_q36_320mb_7nm",
        ]
    ]
    parts = [
        sum(col(area, k + "_mm2") for k in keys)
        for keys in [
            ["cim_weight_area"],
            ["state_sram_area"],
            ["probe_area", "base_logic", "global_overhead"],
            ["ctrl_rtl", "gdn_engine"],
        ]
    ]
    stack(
        a,
        ["12.5M", "Q3-30B\n18M", "Q3.6\n18M", "32M DB", "320M\n7 nm"],
        parts,
        ["CIM", "State SRAM", "Periphery", "Control + GDN"],
        [0, 1, 2, -1],
    )
    for i, v in enumerate(col(area, "total_area_mm2")):
        a.annotate(
            f"{v:.1f}",
            (i, v),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    title(a, "(a) Logic die area", "Estimated area (mm²)")
    p = {r["key"]: r for r in d["power_and_energy_table_q36"]}
    rows = [
        p[k]
        for k in [
            "ar_fair",
            "s1_stress",
            "static_w16",
            "ours_lat_p1",
            "ours_mxfp6_p1",
            "ours_p2_32mb_db256",
            "ours_p3_7nm_320mb",
        ]
    ]
    labels = [
        "AR-\nFair",
        "12.5M\nserial",
        "Static\nW16",
        "FP8",
        "MXFP6",
        "32M\nDB",
        "320M\n7 nm",
    ]
    dyn = col(rows, "dynamic_energy_mj_tok")
    stack(
        b,
        labels,
        [dyn, col(rows, "energy_per_tok_mj") - dyn],
        ["Dynamic", "Static + standby"],
        [0, 1],
    )
    z = b.twinx()
    line(z, range(len(rows)), col(rows, "avg_power_w"), 0, "Power")
    z.set_ylim(0, 1.45 * max(col(rows, "avg_power_w")))
    z.set_ylabel("Power (W)", color=RED)
    z.tick_params(axis="y", colors=RED)
    title(b, "(b) Power and energy", "Energy (mJ/token)")
    v = col(rows, "tok_per_j")
    bars(c, labels, v, [0, 1, 2, -1, -2, 3, 0])
    gain(c, 0, 2.55, v[0], v[3])
    tag(c, f"FP8   {v[3] / v[0]:.2f}× tok/J vs AR-Fair")
    title(c, "(c) System efficiency", "Efficiency (tok/J)")
    save(fig, 9)


def fig10():
    d = exp(7)
    fig, (a, b) = panels(2, 12, 4.5)
    for i, key in enumerate(["top12_q36", "top12_q30"]):
        for j, mode in enumerate(["optimistic", "worst_case"]):
            rows = [
                r for r in d["trace_tiebreak_sweeps"][key] if mode in r["penalty_mode"]
            ]
            line(
                a,
                col(rows, "tiebreak_eps"),
                col(rows, "speedup_vs_exact"),
                2 * i + j,
                MODELS[i] + [" optimistic", " worst case"][j],
            )
    a.axhline(1, color=INK, ls=":", lw=1)
    a.margins(y=0.3)
    a.legend(ncol=2, loc="lower left")
    title(
        a, "(a) Approximate tie breaking", "Speedup vs exact top-8 (×)", "Tolerance ε"
    )
    r = [
        d["live_bf16_forward_hook_audit"][m]["arms"][k]
        for m in ["qwen36_35b", "qwen3_30b_a3b"]
        for k in ["BankTieBreak_Balanced_e0025", "SameBudget_Naive_TailDrop_Control"]
    ]
    groups(
        b,
        [
            "Q3.6\nTie break",
            "Q3.6\nTail drop",
            "Q3-30B\nTie break",
            "Q3-30B\nTail drop",
        ],
        [col(r, "top1_greedy_match_pct"), col(r, "bank_depth_reduction_pct")],
        ["Top-1 match", "Bank depth reduction"],
        [0, -1],
        1.26,
        ".2f",
    )
    b.set_ylim(bottom=-22)
    for label in b.texts:
        if label.xy[1] < 0:
            label.set_position((0, -3))
    b.axhline(0, color=INK, lw=0.85)
    title(b, "(b) Live BF16 evaluation", "Percentage (%)")
    save(fig, 10)


def waveform(a, parity):
    """Decode scalar VCD transitions through the first full commit."""
    names = [
        "clk",
        "gdn_start_p",
        "ext_draft_busy",
        "gdn_busy_w",
        "dbg_gdn_sram_wr_en",
        "gdn_done_w",
    ]
    events = {name: [] for name in names}
    ids = {}
    with (ROOT / parity["qwen36_vcd_path"]).open() as stream:
        for row in stream:
            fields = row.split()
            if fields[:1] == ["$var"] and fields[4] in names:
                ids.setdefault(fields[3], fields[4])
            if "$enddefinitions" in row:
                break
        stop = float("inf")
        for row in stream:
            if row.startswith("#"):
                time = int(row[1:])
                if time > stop:
                    break
            elif row[0] in "01" and row[1:].strip() in ids:
                key = ids[row[1:].strip()]
                events[key].append((time, int(row[0])))
                if key == "gdn_done_w" and row[0] == "1":
                    stop = time + 20000
    clk = np.array(events["clk"])
    period = clk[2, 0] - clk[0, 0]
    assert period == 2000
    origin, end = [t for t, _ in events["gdn_busy_w"][1:3]]
    cycles = (end - origin) // period
    draft = next(t for t, v in events["ext_draft_busy"] if v and t >= origin)
    overlap = (draft - origin) / period
    cap = parity["qwen36_vcd_3round_capture"]
    assert cap["pmu_gdn_exposed_stall_cycles"] == 0
    a.grid(False)
    a.minorticks_off()
    a.set(xlim=(-4, 26), ylim=(-0.35, 7.35))
    a.axvspan(overlap, 18, color="#C6F6D5")
    a.axvline(overlap, color=GREEN, ls="--", lw=1)
    a.axvline(18, color=GREEN, ls="--", lw=1)
    for j, name in enumerate(names):
        t, v = np.array(events[name]).T
        t = (t - origin) / period
        for left, right, offset in [(-4, 11, 0), (cycles - 5, cycles + 8, 18 - cycles)]:
            edges = np.r_[left, t[(t > left) & (t < right)], right]
            levels = v[np.searchsorted(t, edges, side="right") - 1]
            a.step(
                edges + offset,
                5 - j + levels * 0.6,
                where="post",
                lw=1.5,
                color=["#101828", BLUE, BLUE, "#005938", RED, "#005938"][j],
            )
    a.set_yticks(
        np.arange(6) + 0.3,
        [
            "GDN done",
            "SRAM write",
            "GDN busy",
            "DFlash-6L draft",
            "GDN start",
            "500 MHz CLK",
        ],
    )
    a.set_xticks(
        [-4, 0, 4, 8, 14, 18, 22, 26],
        [-4, 0, 4, 8, cycles - 4, cycles, cycles + 4, cycles + 8],
    )
    a.axvspan(11, 13, color="white", zorder=3)
    a.text(
        12, 2.7, "∕∕", ha="center", va="center", weight="bold", fontsize=15, zorder=5
    )
    a.text(
        9.5,
        6.58,
        "Async hidden GDN commit window\nExposed = 0 cyc",
        color="#005938",
        ha="center",
        va="center",
        weight="bold",
        fontsize=9,
        zorder=6,
    )
    a.text(
        22,
        6.5,
        f"{cycles} ticks\nbusy",
        ha="center",
        va="center",
        weight="bold",
        fontsize=8.5,
    )
    title(
        a,
        "(a) Verilator trace   /   first GDN commit",
        "",
        f"VCD ticks relative to busy ↑   (×{cap['cycle_scale_factor']} simulation scaling)",
    )


def fig11():
    p = read(HW / "verilator_e2e_soc_parity.json")
    fig, (a, b, c, d) = panels(4, 15, 8.6)
    waveform(a, p)
    keys = ["AR", "B4a++_StaticW8_Strongest"]
    rows = ordered(
        p["qwen36_35b_verilator_replay"],
        keys + ["Ours_v50_Lat_FP8_Async", "Ours_v50_Frugal32"],
    )
    rows += ordered(p["qwen3_30b_verilator_replay"], keys + ["Ours_v50_Lat"])
    groups(
        b,
        [
            "Q3.6\nAR",
            "Q3.6\nW8",
            "Q3.6\nFP8",
            "Q3.6\n32M-Pool",
            "Q3-30B\nAR",
            "Q3-30B\nW8",
            "Q3-30B\nLat.",
        ],
        [col(rows, k) for k in ["verilator_rtl_tps", "analytic_same_slice_tps"]],
        ["Verilator RTL", "Analytic replay"],
        [-2, 1],
        fmt=".0f",
    )
    title(b, "(b) Same-slice replay", TPS)
    dp = p["dual_simulator_parity"]
    tests = [dp[k + "_reference"] for k in ["iverilog", "verilator"]]
    two = dp["async_overlap_2pass_exposed_stall_test"]
    hidden = np.r_[col(tests, "pmu_hidden"), two["gdn_hidden_cycles"]]
    exposed = np.r_[col(tests, "pmu_exposed"), two["gdn_exposed_stall_cycles"]]
    stack(
        c,
        [
            "Icarus\none pass",
            "Verilator\none pass",
            f"Verilator\ntwo passes (k = {two['k_acc']})",
        ],
        [hidden, exposed],
        ["Hidden", "Exposed"],
        [0, -1],
    )
    for i, (h, e) in enumerate(zip(hidden, exposed)):
        c.text(
            i,
            h + e + 9,
            f"{h} hidden  /  {e} exposed",
            ha="center",
            fontsize=8.5,
            weight="bold",
        )
    title(
        c,
        f"(c) Commit counters   /   {dp['mismatch_count']} simulator mismatches",
        "GDN cycles",
    )
    r = read(HW / "live_qwen36_verilator_hil.json")["prompts"]
    bars(
        d,
        [
            f"{z['workload'].upper()}\n{z['matched_tokens']}/{z['generated_tokens']} exact"
            for z in r
        ],
        col(r, "verilator_hil_tps"),
        [-2, -1, -2, -1],
        head=1.5,
    )
    z = d.twinx()
    acc = col(r, "mean_accepted_per_round")
    line(z, range(len(r)), acc, 2, "Accepted tokens")
    z.set_ylim(-7, max(acc) * 1.09)
    z.set_yticks([0, 3, 6, 9, 12])
    z.set_ylabel("Accepted tokens per round", color=GREEN)
    z.tick_params(axis="y", colors=GREEN)
    title(d, "(d) Live Qwen3.6 hardware-in-the-loop replay", TPS)
    save(fig, 11)


def layout_image(a, meta, soc):
    # Remove the original raster's title and axes at its near-white die outline.
    im = Image.open(ROOT / meta["png_path"]).convert("RGB")
    rgb = np.asarray(im)
    dark = rgb.max(axis=2) < 65
    y = np.where(dark.sum(axis=1) > im.width * 0.5)[0]
    x = np.where(dark.sum(axis=0) > im.height * 0.5)[0]
    crop = im.crop((x.min(), y.min(), x.max() + 1, y.max() + 1))
    bright = np.asarray(crop).min(axis=2) > 135
    ys = np.where(bright.sum(axis=1) > 0.7 * crop.width)[0]
    xs = np.where(bright.sum(axis=0) > 0.7 * crop.height)[0]
    crop = crop.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    crop = ImageEnhance.Contrast(crop).enhance(1.2)
    crop = ImageEnhance.Color(crop).enhance(1.5)
    crop = ImageEnhance.Brightness(crop).enhance(1.8)
    w = meta["die_width_um"]
    a.imshow(crop, extent=(0, w, 0, w), interpolation="bilinear")
    a.tick_params(color="white", which="both")
    a.set_xlabel(f"{w:.1f} × {meta['die_height_um']:.1f} µm")
    a.set_ylabel("Distance (µm)")
    regions = (
        [
            (0.035, 0.035, 0.93, 0.93, "I/O & Bus Ring", "#FFEC5C"),
            (0.09, 0.55, 0.48, 0.29, "ra_prism_ctrl", "#5AEBFF"),
            (0.61, 0.55, 0.30, 0.29, "w4a8_probe", "#FF95EB"),
            (0.09, 0.14, 0.82, 0.33, "po2_spill_arbiter", "#6CFFB7"),
        ]
        if soc
        else [
            (
                0.09,
                0.11,
                0.82,
                0.78,
                f"gdn_rankk_commit ({exp(1)['gdn_physics_exact']['num_mac16_slices']}-Slice Core)",
                "#5AEBFF",
            )
        ]
    )
    for x, y, dx, dy, label, color in regions:
        a.add_patch(
            Rectangle(
                (x * w, y * w), dx * w, dy * w, fill=False, ec=color, ls="--", lw=1.5
            )
        )
        a.text(
            (x + dx / 2) * w,
            (y + dy - 0.04) * w,
            label,
            ha="center",
            va="center",
            color=color,
            fontsize=8.2,
            weight="bold",
            bbox=dict(fc="#07122C", ec="none", pad=1.3),
        )
    if soc:
        a.text(
            w * 0.5,
            w * 0.083,
            "Schematic regions only",
            ha="center",
            va="center",
            color="white",
            weight="bold",
            fontsize=8.5,
            bbox=dict(fc="#07122C", ec="none", pad=1),
        )
    else:
        a.plot([w * 0.62, w * 0.62 + 100], [w * 0.19] * 2, lw=3, color="white")
        a.text(
            w * 0.62 + 50,
            w * 0.215,
            "100 µm",
            ha="center",
            color="white",
            weight="bold",
        )


def fig12():
    sig = read(HW / "asic_fpga_signoff_summary.json")
    pdk = sig["multi_pdk_opensta"]
    fpga = sig["ecp5_85k_fpga"]
    probe, arb, ctrl, gdn, soc = mods = [
        "w4a8_probe_top8_v5",
        "nmp_po2_spill_arbiter_v5",
        "ra_prism_v5_ctrl",
        "gdn_rankk_commit_v5",
        "resispec_soc_top_v5",
    ]
    fig = plt.figure(figsize=(15, 9), layout="constrained")
    gs = fig.add_gridspec(2, 6, height_ratios=[1.18, 1], hspace=0.10, wspace=0.16)
    a, b, t = [fig.add_subplot(gs[0, i : i + 2]) for i in [0, 2, 4]]
    c, d = [fig.add_subplot(gs[1, i : i + 3]) for i in [0, 3]]
    s, g = [sig["nangate45_pnr_and_gdsii"][k] for k in [soc, gdn]]
    layout_image(a, s, True)
    layout_image(b, g, False)
    a.set_title("(a) SoC routing   /   45 nm")
    b.set_title("(b) GDN routing   /   45 nm")
    t.axis("off")
    t.set_title("Signoff summary")
    interp = pdk["28nm_calibrated_interp"]
    rows = [["45 nm post-route", "SoC", "GDN"]]
    for label, key, fmt in [
        ("Side (µm)", "die_width_um", ",.0f"),
        ("Cell references", "stdcell_refs", ","),
        ("DRC violations", "post_route_drc_violations", "g"),
        ("Fmax (MHz)", "fmax_mhz", ".2f"),
        ("500 MHz WNS (ns)", "wns_ns", ".2f"),
    ]:
        rows.append([label] + [format(m[key], fmt) for m in [s, g]])
    rows += [
        ["28 nm interpolated", "SoC", "PRISM"],
        ["Fmax (MHz)"] + [f"{interp[m]['fmax_mhz']:.1f}" for m in [soc, ctrl]],
        ["ECP5-85K", "SoC", "GDN"],
        ["Fmax (MHz)"] + [f"{fpga[m]['post_route_fmax_mhz']:.2f}" for m in [soc, gdn]],
    ]
    table = t.table(
        cellText=rows,
        cellLoc="center",
        colWidths=[0.49, 0.27, 0.24],
        bbox=[0.01, 0.06, 0.98, 0.92],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    for (i, j), cell in table.get_celld().items():
        cell.set_linewidth(0.85)
        if i in [0, 6, 8]:
            cell.set_facecolor("#FFE2BE")
            cell.set_text_props(weight="bold")
        if (i, j) == (5, 1):
            cell.set_text_props(color=RED, weight="bold")
    for ax in [c, d]:
        ax.grid(axis="y", color="#D1D5DB", ls=":", lw=0.55, zorder=0)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    vals = [
        [
            pdk[k][m]["fmax_mhz"]
            for k in ["sky130hd_130nm", "nangate45_45nm", "asap7_7nm"]
        ]
        for m in [probe, ctrl, gdn, soc]
    ]
    groups(
        c,
        ["Sky130HD", "NanGate45", "ASAP7"],
        vals,
        ["W4A8", "PRISM", "GDN", "SoC"],
        [0, 1, 2, -1],
        1.35,
        ".0f",
        4,
    )
    title(c, "(c) OpenSTA timing estimates", "Maximum clock (MHz)")
    vals = [
        [100 * fpga[m][key + "_used"] / fpga[m][den + "_avail"] for m in mods]
        for key, den in [
            ("trellis_comb", "trellis_comb"),
            ("trellis_ff", "trellis_comb"),
            ("mult18x18d", "mult18x18d"),
        ]
    ]
    groups(
        d,
        [
            f"{name}\n{fpga[m]['post_route_fmax_mhz']:.2f} MHz"
            for name, m in zip(["W4A8", "Po2", "PRISM", "GDN", "SoC"], mods)
        ],
        vals,
        ["Combinational", "FF / logic sites", "DSP"],
        [0, 1, -1],
        1.23,
        ncol=3,
    )
    title(d, "(d) ECP5-85K resource use and routed clock", "Utilization (%)")
    save(fig, 12)


def fig13():
    d = exp(10)
    q = exp(11)["p0_3_iso_area_all_nmp_design_space"]
    fig, (a, b, c, f) = panels(4, 14.6, 9.2)
    chk = d["p0_1_real_40L_logits_injection_summary"]["chained_3x8_24tok"]
    formats = ["BF16", "FP8_E4M3", "MXFP6_E2M3_bs32", "Q7_Block32", "Q7_Unscaled"]
    labels = ["BF16", "FP8-E4M3", "MXFP6\nblock 32", "Q7\nblock 32", "Q7\nunscaled"]
    vals = [
        [chk[k + s]["mean_state_rel_l2"] for k in formats] for s in ["_Seq", "_RankK"]
    ]
    groups(a, labels, vals, ["Sequential", "Rank-k async"], [0, -1])
    a.set_yscale("log")
    a.set_ylim(0.001, 3)
    for i, pair in enumerate(zip(*vals)):
        for j, y in enumerate(pair):
            # Always raise the taller bar's label, including the unscaled Q7 reversal.
            a.annotate(
                f"{y:.4f}",
                (i + (j - 0.5) * 0.39, y),
                xytext=((j - 0.5) * 8, 5 + 12 * (y == max(pair))),
                textcoords="offset points",
                ha="center",
                fontsize=8.3,
                weight="bold",
            )
    title(a, "(a) State fidelity   /   3 × 8 chained tokens", "Mean relative L2 error")
    drift = d["p1_3_long_context_drift_1k_32k"]["mean_rel_l2_across_layers"]
    ctx = ["1K", "4K", "16K", "32K"]
    for i, key in enumerate([k + "_RankK" for k in formats] + ["FP8_E4M3_Seq"]):
        line(
            b,
            range(4),
            [drift[key][k] for k in ctx],
            i,
            ["BF16", "FP8", "MXFP6", "Q7 block", "Q7 unscaled", "FP8 sequential"][i],
        )
    ticks(b, ctx)
    b.set_yscale("log")
    b.set_ylim(0.004, 2.7)
    b.legend(ncol=3, loc="upper center")
    title(
        b, "(b) Long-context state drift", "Mean relative L2 error", "Context (tokens)"
    )
    keys = ["Arch_" + s for s in ["A", "B", "C", "D", "E", "F20", "F20_Iso", "F24_Iso"]]
    rows = [q[k]["rows"] for k in ["qwen36_35b", "qwen3_30b"]]
    for i, (idx, name) in enumerate(
        zip(
            [0, 1, 3, 4, 6, 7],
            [
                "A • CIM",
                "B • NMP",
                "D • KV",
                "E • Hot 6T",
                "F20 • iso-area",
                "F24 • iso-area",
            ],
        )
    ):
        by_ctx = {
            r["context_len"]: r["throughput_tok_s"]
            for r in rows[0]
            if r["config_name"] == keys[idx]
        }
        line(c, range(4), [by_ctx[k] for k in [2048, 8192, 16384, 32768]], i, name)
    ticks(c, ["2K", "8K", "16K", "32K"])
    c.margins(y=0.23)
    c.legend(ncol=3, loc="upper center")
    title(c, "(c) Qwen3.6 architecture sweep", TPS, "Context (tokens)")
    selected = [ordered([z for z in r if z["context_len"] == 2048], keys) for r in rows]
    eff = [col(r, "area_eff_tps_per_mm2") for r in selected]
    groups(
        f,
        [
            "A\nCIM",
            "B\nNMP",
            "C\n6T",
            "D\nKV",
            "E\nHot 6T",
            "F20\nNMP",
            "F20\niso",
            "F24\niso",
        ],
        eff,
        MODELS,
        [0, -1],
        1.48,
    )
    ratios = [v[1] / v[0] for v in eff]
    area = col(selected[0], "area_mm2")
    tag(
        f,
        f"B vs A   {min(ratios):.2f}×–{max(ratios):.2f}× area efficiency   /   {100 * (area[1] / area[0] - 1):.1f}% area",
        0.81,
    )
    gain(f, -0.195, 0.805, eff[0][0], eff[0][1])
    title(f, "(d) Area efficiency at 2K context", "Throughput density (tok/s/mm²)")
    save(fig, 13)


def fig14():
    d = exp(11)
    fig, (a, b, c, f) = panels(4, 15, 9.6)
    r = ordered(
        d["p0_5_and_p1_4_deltalog_and_tail_stall"],
        [
            "seq_sram_24mb_sync",
            "rankk_fp8_sync",
            "deltalog_periodic_sync_arXiv2608",
            "offchip_dram_sync",
            "rankk_fp8_async_1RW_6T",
            "rankk_fp8_async_Banked1R1W",
            "rankk_mxfp6_1312L_async",
        ],
    )
    mean = col(r, "gdn_mean_exposed_us")
    names = ["Seq.", "FP8 sync", "DeltaLog", "DRAM", "1RW", "1R1W", "MXFP6"]
    groups(
        a,
        [f"{k}\n{v:.3f}" for k, v in zip(names, mean)],
        [mean, col(r, "gdn_exposed_p95_us"), col(r, "gdn_exposed_p99_us")],
        ["Mean", "95th", "99th"],
        [-2, 1, 2],
    )
    line(a, range(len(r)), col(r, "gdn_exposed_max_us"), 0, "Max round tail")
    # Linear below 1 µs preserves exact zero percentiles, logarithmic above.
    a.set_yscale("symlog", linthresh=1)
    a.set_ylim(0, 8000)
    a.set_yticks([0, 0.5, 1, 10, 100, 1000], ["0", "0.5", "1", "10", "100", "1000"])
    a.legend(loc="upper center", ncol=4)
    gain(a, 1.74, 4.46, mean[2], mean[5])
    tag(a, f"1R1W   {mean[2] / mean[5]:.1f}× lower mean stall vs DeltaLog", 0.81, 0.62)
    title(
        a,
        "(a) Exposed GDN stalls",
        "Stall (µs, linear below 1 µs)",
        "Commit mode and mean stall (µs)",
    )
    ctrl = d["p1_2_controller_latency_comparison"]
    keys = [
        "HW_RA_PRISM_0.012us",
        "SW_RAPRISM_Equiv_0.5us",
        "SW_RAPRISM_Equiv_2.0us",
        "SW_RAPRISM_Equiv_15.0us",
        "OnChip_RISCV_0.5us",
        "OnChip_RISCV_15.0us",
        "HostSync_15pct",
        "HostSync_40pct",
    ]
    v = [
        col(ordered([r for r in ctrl if r["model"] == m], keys), "throughput_tok_s")
        for m in ["qwen36_35b", "qwen3_30b"]
    ]
    groups(
        b,
        [
            "PRISM\n12 ns",
            "SW\n0.5 µs",
            "SW\n2 µs",
            "SW\n15 µs",
            "RISC-V\n0.5 µs",
            "RISC-V\n15 µs",
            "Host\n15%",
            "Host\n40%",
        ],
        v,
        MODELS,
        [-2, 1],
        fmt=".0f",
    )
    title(b, "(b) Controller latency sensitivity", TPS)
    sens = d["p1_5_parameter_sensitivity"]
    sw = sens["nmp_bandwidth_sweep"]
    for i, k in enumerate(["ours_tps", "static_w8_tps"]):
        line(
            c,
            col(sw, "aggregate_nmp_bw_gbps"),
            col(sw, k),
            i,
            ["ResiSpec-CIM", "Static W8"][i],
        )
    c.set_ylim(550, 1550)
    c.legend(loc="upper left")
    z = c.inset_axes([0.51, 0.16, 0.44, 0.30])
    dn = sens["density_uncertainty"]
    line(z, col(dn, "macro_density_scale"), col(dn, "ours_tps_per_mm2"), 2, "Density")
    z.tick_params(labelsize=7.5)
    z.set_title("Efficiency (tok/s/mm²)", fontsize=8.5, pad=3)
    z.set_xlabel("Macro density scale (×)", fontsize=8, labelpad=1)
    title(c, "(c) Bandwidth and macro density", TPS, "Aggregate NMP bandwidth (GB/s)")
    batch = d["p1_6_batch_size_scaling"]
    q = batch["qwen36_35b"]
    vals = [
        col(q, k + "_total_tps")
        for k in ["fixed24mb_fp8", "fixed24mb_mxfp6", "scaled_sram"]
    ]
    groups(
        f,
        col(q, "batch_size"),
        vals,
        ["FP8 24 MiB", "MXFP6 24 MiB", "Scaled SRAM"],
        [0, 1, -2],
    )
    line(
        f,
        range(len(q)),
        col(batch["qwen3_30b"], "fixed24mb_fp8_total_tps"),
        0,
        "Q3-30B 24 MiB",
    )
    f.legend(loc="upper center", ncol=2)
    title(
        f,
        "(d) Batch scaling   /   Qwen3.6 vs Qwen3-30B",
        "Total throughput (tok/s)",
        "Batch size",
    )
    save(fig, 14)


if __name__ == "__main__":
    suite = [
        fig2,
        fig3,
        fig4,
        fig5,
        fig6,
        fig7,
        fig8,
        fig9,
        fig10,
        fig11,
        fig12,
        fig13,
        fig14,
    ]
    for number in list(map(int, sys.argv[1:])) or range(2, 15):
        if not 2 <= number <= 14:
            raise ValueError(number)
        suite[number - 2]()

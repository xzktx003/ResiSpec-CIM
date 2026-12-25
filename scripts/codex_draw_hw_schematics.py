"""Render CPU-only paper candidates. Coordinates are in diagram units, origin at top left."""

import os
import re
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle
from matplotlib.font_manager import FontProperties
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "docs/paper_figures_candidates/codex_hw"
mpl.rcParams.update(
    {"pdf.fonttype": 42, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"}
)
WHITE = "#ffffff"
DPI = 300
FORBIDDEN = r"v5\.0|V5\.0|Clover|P[123]|Pillar|Frugal|[\u3400-\u9fff]"


def origin(x, y):
    global ox, oy
    ox, oy = x, y


def box(x, y, w, h, fill=WHITE, edge=None, lw=1, style="-"):
    ax.add_patch(
        Rectangle(
            (ox + x, oy + y),
            w,
            h,
            facecolor=fill,
            edgecolor=edge or ink,
            linewidth=lw,
            linestyle=style,
            zorder=2,
        )
    )


def line(*points, c=None, lw=1, arrow=False, dash=False):
    xs, ys = zip(*[(ox + x, oy + y) for x, y in points])
    ax.plot(
        xs,
        ys,
        color=c or ink,
        lw=lw,
        ls="--" if dash else "-",
        zorder=2,
        solid_capstyle="butt",
    )
    if arrow:
        x, y = points[-1]
        a, b = points[-2]
        u, v = (x > a) - (x < a), (y > b) - (y < b)
        poly(
            [
                (x, y),
                (x - 7 * u + 3 * v, y - 7 * v + 3 * u),
                (x - 7 * u - 3 * v, y - 7 * v - 3 * u),
            ],
            c or ink,
            c or ink,
        )


def poly(points, fc, ec=None):
    ax.add_patch(
        Polygon(
            [(ox + x, oy + y) for x, y in points], fc=fc, ec=ec or ink, lw=0.9, zorder=2
        )
    )


def label(x, y, w, s, size=14, bold=False, c=None, rot=0):
    assert not re.search(FORBIDDEN, s), s
    weight = "bold" if bold else "normal"
    prop = FontProperties(size=size * 0.96, weight=weight)
    width = renderer.get_text_width_height_descent(s, prop, "$" in s)[0] / 4
    size *= min(1, (w - 5) / max(width, 1))
    if size < 10:
        print("Small type", round(size, 1), s)
    t = ax.text(
        ox + x,
        oy + y,
        s,
        ha="center",
        va="center",
        fontsize=size * 0.96,
        weight=weight,
        color=c or ink,
        rotation=rot,
        zorder=3,
    )
    texts.append(t)


def cell(x, y, w, h, s, fc=WHITE, size=14, bold=False, c=None):
    box(x, y, w, h, fc)
    rows = s.split("\n")
    for i, r in enumerate(rows):
        label(
            x + w / 2,
            y + h * (i + 0.5) / len(rows),
            w - 2,
            r,
            min(size, h / len(rows) * 0.73),
            bold,
            c,
        )


def frame(x, y, w, h, s, color, light):
    origin(x, y)
    box(0, 0, w, h, lw=1.15)
    if blue:
        ax.scatter(
            [x + i for i in range(7, w, 11) for j in range(36, h, 11)],
            [y + j for i in range(7, w, 11) for j in range(36, h, 11)],
            s=0.48,
            c="#ccdae4",
            lw=0,
            zorder=2,
        )
    cell(0, 0, w, 29, s, color if blue else light, 16, True, WHITE if blue else ink)


def grid(x, y, w, h, n, m, fc, ec=None):
    box(x, y, w, h, fc)
    for i in range(1, n):
        line((x + w * i / n, y), (x + w * i / n, y + h), lw=0.6, c=ec)
    for i in range(1, m):
        line((x, y + h * i / m), (x + w, y + h * i / m), lw=0.6, c=ec)


def ff(x, y, h, w=23):
    box(x, y, w, h, WHITE)
    label(x + w / 2, y + h / 2 - 3, h - 10, "D-FF", 12, True, rot=90)
    line((x + w / 2 - 6, y + h), (x + w / 2, y + h - 7), (x + w / 2 + 6, y + h))


def mux(x, y, w, h, s="MUX"):
    poly([(x, y), (x + w, y + h * 0.2), (x + w, y + h * 0.8), (x, y + h)], amber)
    label(x + w * 0.45, y + h / 2, h * 0.78, s, 12, True, rot=90)


def op(x, y, s, r=11, fc=WHITE):
    ax.add_patch(Circle((ox + x, oy + y), r, fc=fc, ec=ink, lw=1, zorder=2))
    if s in ["+", "×"]:
        a = r * 0.72 if s == "×" else r
        for d, e in [(a, a), (a, -a)] if s == "×" else [(a, 0), (0, a)]:
            line((x - d, y - e), (x + d, y + e))
    else:
        label(x, y, 2 * r, s, 14, True)


def bus(x, y, end, s, c):
    line((x, y), (end, y), c=c, lw=2, arrow=True)
    mid = (x + end) / 2
    line((mid - 4, y + 6), (mid + 4, y - 6), c=c)
    label(mid, y - 15, abs(end - x), s, 13, True, c)


def begin(title, subtitle, height):
    global fig, ax, renderer, texts, ink, B, G, R, A, b, g, r, amber, H
    H = height
    if blue:
        ink, B, G, R, A = "#1B365D", "#1B365D", "#0D9488", "#C2410C", "#475569"
        b, g, r, amber = "#e2ebf4", "#cff5ef", "#ffeadc", "#e8edf1"
    else:
        ink, B, G, R, A = "#000000", "#2563EB", "#16A34A", "#DC2626", "#D97706"
        b, g, r, amber = "#DBEAFE", "#DCFCE7", "#FEE2E2", "#FEF3C7"
    fig = plt.figure(figsize=(16, H / 75), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(H, 0))
    ax.axis("off")
    renderer = fig.canvas.get_renderer()
    texts = []
    origin(0, 0)
    box(6, 6, 1188, H - 12, lw=1.2)
    cell(
        6, 6, 1188, 40, title, ink if blue else WHITE, 22, True, WHITE if blue else ink
    )
    cell(6, 46, 1188, 26, subtitle, g if blue else b, 15, True)


def finish(name):
    path = OUT / (name + ("_codex_jssc_v2" if blue else "_codex_isscc_v1"))
    rects = []
    for t in texts:
        q = t.get_window_extent(renderer)
        assert q.xmin > 0 and q.ymin > 0 and q.xmax < 4800 and q.ymax < H * 4, (
            t.get_text()
        )
        for p, u in rects:
            if q.overlaps(p):
                raise ValueError((u, t.get_text()))
        rects.append((q, t.get_text()))
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    with Image.open(path.with_suffix(".png")) as im:
        assert im.size == (4800, H * 4) and abs(im.info["dpi"][0] - 300) < 0.01
        print(
            path.name,
            im.size,
            *(path.with_suffix(ext).stat().st_size for ext in [".png", ".pdf"]),
            flush=True,
        )


def stack(x, y):
    frame(x, y, 380, 250, "TIER 1   /   3D-HB DRAM–NMP   ·   500 MHz", B, b)
    for i in reversed(range(3)):
        dy = 42 + i * 11
        poly([(12, dy + 22), (58, dy), (359, dy), (313, dy + 22)], b, B)
        box(12, dy + 22, 301, 11, b, B)
        poly([(313, dy + 22), (359, dy), (359, dy + 11), (313, dy + 33)], b, B)
    for i in range(16):
        x0 = 20 + i * 18
        line((x0, 65), (x0, 106), c=B, lw=1.3)
        box(x0 - 3, 98, 6, 6, amber, A)
    label(181, 53, 230, "Hybrid-bonded bank stack", 13, True)
    grid(12, 108, 272, 40, 16, 4, b, B)
    cell(12, 148, 272, 23, "In-bank GEMV / GEMM PEs", b, 14, True)
    grid(293, 108, 75, 40, 4, 4, amber, A)
    cell(293, 148, 75, 23, "DDR ×4", amber, 13, True)
    label(190, 188, 367, "16 NMP channels × 16 GB/s = 256 GB/s", 15, True, B)
    label(190, 211, 364, "4 normal DDR channels   ·   64 GB/s", 15, True)
    label(190, 233, 365, "DRAM standby   ·   300 mW", 14)


def placement(x, y):
    frame(x, y, 380, 250, "In-place draft   /   100% routed cold experts", B, b)
    for i, (key, value) in enumerate(
        [
            ("DFlash-6L", "177.56 MiB"),
            ("DFlash2-5L", "117.79 MiB"),
            ("lm_head", "257.66 MiB"),
        ]
    ):
        cell(10, 39 + i * 24, 203, 24, key, b, 14, True)
        cell(213, 39 + i * 24, 157, 24, value)
    label(
        190,
        126,
        367,
        "Unpinned weights   ·   0 B external → CIM BL writes",
        14,
        True,
        R,
    )
    cell(10, 142, 180, 44, "Qwen3.6\n10,240 experts", b, 14, True)
    cell(190, 142, 180, 44, "Qwen3-30B\n6,144 experts", b, 14, True)
    label(190, 201, 365, "Offline CoAct DSATUR graph coloring", 14, True)
    label(190, 226, 365, "Top-25% Po2 dual-home shadow", 15, True, A)


def bridge(x, y):
    frame(x, y, 380, 250, "3D hybrid bonding   /   vertical interconnect", R, r)
    for i in range(12):
        u = 22 + i * 30
        box(u - 8, 43, 16, 7, b, B)
        line((u, 50), (u, 79), c=B if i < 6 else R, lw=2, arrow=True)
        box(u - 8, 80, 16, 7, r, R)
    cell(10, 96, 360, 28, "Activation / logit bus   ·   256 GB/s", b, 15, True)
    cell(10, 134, 99, 46, "CIM write\nport", r, 14, True)
    bus(109, 162, 237, "4x1024b", R)
    cell(237, 134, 133, 46, "BL drivers\n400 MHz", r, 14, True)
    label(190, 199, 365, "204.8 GB/s total ceiling   ·   0.27 pJ/bit", 16, True, R)
    label(190, 229, 365, "Normal-channel dynamic tail spill   ·   M ≤ 2", 14, True)


def cim(x, y, w, h):
    frame(x, y, w, h, "400 MHz   /   18.0 MiB EvaCIM   ·   SCR = 32", G, g)
    label(w / 2, 47, w - 12, "MXFP-CIM pool   ·   3.9349 mm²/MiB = 70.83 mm²", 15, True)
    end = h - 150
    box(12, 66, 33, end - 66, g)
    label(
        28,
        (66 + end) / 2,
        end - 70,
        "WL + PWM" if blue else "WL decoder / PWM",
        14,
        True,
        rot=90,
    )
    for i in range(8):
        for j in range(4):
            dw, dh = (w - 61) / 8, (end - 66) / 4
            grid(49 + i * dw, 66 + j * dh, dw - 3, dh - 3, 4, 3, g, G)
    cell(
        12,
        end,
        w - 24,
        25,
        "Shared decoder, PWM, column MUX / ADC   ·   32 sub-arrays",
        g,
        14,
        True,
    )
    cell(
        12,
        end + 34,
        w - 24,
        26,
        "Pinned fc.weight 17.01 MiB   +   L0 0.99 MiB",
        WHITE,
        14,
        True,
    )
    grid(12, end + 70, 84, 66, 8, 6, g, G)
    line((96, end + 103), (119, end + 103), arrow=True)
    cell(
        119,
        end + 70,
        w - 131,
        66,
        "1.0 MiB W4A8 four-layer probe CIM\nw4a8_probe_top8_v5   ·   3.935 mm²",
        g,
        15,
        True,
    )


def sram(x, y, w, h):
    frame(x, y, w, h, "500 MHz   /   24.00 MiB banked 1R1W 6T SRAM", B, b)
    label(w / 2, 48, w - 12, "3.0127 mm²/MiB = 72.31 mm²   ·   1,024 GB/s", 15, True)
    for i, s in enumerate(["Odd", "Even"]):
        u = 12 + i * w / 2
        cell(u, 65, w / 2 - 24, 22, s + " banks", b, 14, True)
        grid(u, 87, w / 2 - 24, h - 268, 12, 5, b, B)
    t = h - 181
    for i, s in enumerate(["↓ Read   1024 B/cyc", "↑ Write   1024 B/cyc"]):
        label(w * (0.25 + 0.5 * i), t + 15, w / 2 - 8, s, 14, True, B)
    cell(
        12,
        t + 32,
        w - 24,
        27,
        "gdn_rankk_commit_v5   ·   64 slices / 1,024 lanes",
        r,
        14,
        True,
    )
    for i in range(9):
        u = w / 2 + (i - 4) * 34
        line((u, t + 59), (u, t + 92))
        op(u, t + 75, "×", 10, r)
    cell(12, t + 92, w - 24, 24, "9,216 × (8 × 8) multipliers", r, 14, True)
    label(w / 2, t + 131, w - 12, "OpenSTA 4.5536 mm²   ·   VCD 0.875 W", 14, True)
    cell(
        12,
        t + 146,
        w - 24,
        24,
        "nmp_po2_spill_arbiter_v5   ·   0.0256 mm²",
        amber,
        14,
        True,
    )


def ctrl(x, y, w, h):
    frame(x, y, w, h, "250 MHz   /   ra_prism_v5_ctrl", A, amber)
    label(
        w / 2,
        50,
        w - 10,
        "Three-stage multiplier-free pipeline   ·   12.0 ns",
        15,
        True,
    )
    cy = (h - 13) / 2 if h > 180 else 82
    for i, s in enumerate(["S1\nDepth", "S2\nCost", "S3\nArgmax"]):
        u = 10 + i * (w - 20) / 3
        d = (w - 20) / 3
        cell(
            u,
            cy - 28 if h > 180 else cy - 19,
            d - 40,
            56 if h > 180 else 38,
            s,
            amber,
            16,
            True,
        )
        line((u + d - 40, cy), (u + d - 23, cy), arrow=True)
        ff(u + d - 23, cy - 33 if h > 180 else cy - 22, 66 if h > 180 else 44)
    label(
        w * (0.5 if h > 180 else 0.25),
        h - (49 if h > 180 else 14),
        w / 2 if h < 180 else w - 10,
        "LTP = 106   ·   190.4k GE",
        15,
        True,
    )
    label(
        w * (0.5 if h > 180 else 0.75),
        h - (23 if h > 180 else 14),
        w / 2 if h < 180 else w - 10,
        "0.1294 mm²   ·   12.3 mW",
        16,
        True,
        A,
    )


def system():
    begin(
        "ResiSpec-CIM   |   Heterogeneous 3D-HB NMP and MXFP-CIM",
        "Tier 0   ·   28 nm logic base die   |   Qwen3.6  197.78 mm²   /   Qwen3-30B  183.63 mm²   |   +15% routing   |   204-pin digital SoC",
        894,
    )
    stack(18, 84)
    if blue:
        placement(18, 357)
        bridge(18, 630)
        origin(0, 0)
        for y in [334, 607]:
            line((190, y), (190, y + 23), arrow=True, c=B, lw=2)
        line((398, 748), (410, 748), (410, 258), (422, 258), arrow=True, c=R, lw=2)
        cim(422, 84, 760, 312)
        sram(422, 416, 760, 304)
        ctrl(422, 738, 760, 142)
        origin(0, 0)
        for y, d in [(396, 20), (720, 18)]:
            line((795, y), (795, y + d), arrow=True, c=B, lw=2)
    else:
        placement(410, 84)
        bridge(802, 84)
        origin(0, 0)
        for x in (208, 600, 992):
            line((x, 334), (x, 366), arrow=True, lw=2, c=B)
        line((208, 350), (992, 350), c=B, lw=2)
        cim(18, 366, 380, 514)
        sram(410, 366, 380, 514)
        ctrl(802, 366, 380, 248)
        frame(802, 630, 380, 250, "Control and data interfaces", A, amber)
        for i, (s, d, t) in enumerate(
            [
                ("Probe", "Top-8 masks", "Po2 + spill"),
                ("Depth", "16 banks", "Width select"),
                ("GDN", "State RMW", "SRAM"),
                ("NMP", "Activations", "Logic die"),
            ]
        ):
            y = 42 + 51 * i
            cell(10, y, 93, 38, s, b if i > 1 else amber, 14, True)
            bus(103, y + 27, 251, d, B if i > 1 else A)
            cell(251, y, 119, 38, t, g if i == 3 else WHITE, 14, True)
    finish("fig01_system_arch")


def memory(x, y):
    frame(
        x,
        y,
        574,
        290,
        "24.00 MiB banked 1R1W SRAM   ·   500 MHz   ·   1,024 GB/s",
        B,
        b,
    )
    for i, s in enumerate(["Odd", "Even"]):
        u = 10 + i * 88
        cell(u, 40, 80, 22, s + " 1R+1W", b, 13, True)
        grid(u, 62, 80, 65, 8, 7, b, B)
    cell(186, 40, 378, 29, "30-layer GDN state   ·   30 × 32 × 128 × 128", b, 15, True)
    for i, s in enumerate(
        [
            "FP8   15.00 MiB   |   KV 6.13 MiB / 627 tokens",
            "MXFP6   11.72 MiB   |   KV 9.41 MiB / 963 tokens",
        ]
    ):
        cell(186, 69 + i * 29, 378, 29, s, WHITE, 14, True)
    cell(
        10,
        136,
        554,
        26,
        "2.87 MiB ring delta-log FIFO   ·   16 slots of BF16 kₜ, δₜ, αₜ",
        amber,
        14,
        True,
    )
    grid(10, 162, 554, 13, 16, 1, amber, A)
    label(287, 191, 562, "Block-32 MXFP6   ·   25 bytes   ·   6.25 b/element", 15, True)
    cell(10, 207, 161, 36, "1 B shared E8M0 exp.", r, 14, True)
    cell(171, 207, 393, 21, "32 × 6b E2M3 elements", g, 14, True)
    grid(171, 228, 393, 15, 32, 1, g, G)
    label(
        287,
        266,
        556,
        "Shared scaling limits clipping   ·   max |S| = 20.34   ·   RMS = 0.0264",
        14,
        True,
        R,
    )


def merger(x, y):
    frame(
        x,
        y,
        574,
        290,
        "gdn_rankk_commit_v5   /   Inverse-order polynomial decay",
        A,
        amber,
    )
    cell(10, 42, 129, 62, "Accepted prefix\n1 ≤ k_acc ≤ 16", amber, 15, True)
    line((139, 73), (164, 73), arrow=True)
    cell(
        164,
        42,
        228,
        62,
        "Prefix merger\n" + r"$\Gamma_k=Π_{m=1}^{k}\alpha_m$",
        amber,
        16,
        True,
    )
    line((392, 73), (423, 73), arrow=True)
    mux(423, 36, 32, 75)
    line((455, 73), (480, 73), arrow=True)
    cell(480, 42, 84, 62, "Decay\ngate", r, 14, True)
    label(
        174,
        133,
        330,
        r"$\tilde{\mathbf{u}}_j=(Π_{m=j+1}^{k}\alpha_m)\,\mathbf{k}_j$",
        19,
    )
    line((440, 124), (440, 104), arrow=True, c=R)
    cell(329, 124, 235, 43, "k_acc > 8   ·   Pass 2\nenable_gamma = 0", r, 14, True)
    label(169, 165, 310, "Passes = ⌈k_acc / 8⌉ ∈ {1, 2}", 16, True)
    line((522, 104), (522, 114), (569, 114), (569, 187), c=B, lw=1.5)
    line((14, 187), (569, 187), lw=2, c=B)
    for i in range(8):
        u = 11 + 69 * i
        line((u + 34, 187), (u + 34, 204), c=B, arrow=True)
        grid(u, 204, 64, 31, 8, 2, b, B)
    label(
        287,
        253,
        559,
        "Broadcast   ·   64 slices × 16 lanes = 1,024 parallel lanes",
        16,
        True,
        B,
    )
    label(
        287,
        275,
        559,
        "LTP = 64   ·   4.5536 mm²   ·   9,216 total 8 × 8 multipliers",
        14,
        True,
    )


def reduce_tree(x, y, dx, dy, count, rot=False, s="+"):
    """Pair adjacent wires. Carry an unmatched term to the next level."""

    def pt(a, b):
        return (x + b, y + a) if rot else (x + a, y + b)

    wires = [i * dx for i in range(count)]
    depth = 0
    while len(wires) > 1:
        nxt = []
        for i in range(0, len(wires), 2):
            pair = wires[i : i + 2]
            center = sum(pair) / len(pair)
            for a in pair:
                line(
                    pt(a, depth + (10 if depth and s == ">" else 0)),
                    pt(a, depth + dy * 0.45),
                    pt(center, depth + dy * 0.45),
                    pt(center, depth + dy),
                )
            if len(pair) == 2:
                op(*pt(center, depth + dy), s, 10, amber if s == ">" else WHITE)
            nxt.append(center)
        wires = nxt
        depth += dy
    return pt(wires[0], depth)


def lane(x, y):
    w, h = (574, 600) if blue else (1164, 266)
    frame(
        x,
        y,
        w,
        h,
        "Single lane   /   1 decay + 8 rank-1 products   ·   9 × (8 × 8)",
        R,
        r,
    )
    if blue:
        for i in range(9):
            v = 60 + i * 42
            cell(
                10,
                v - 15,
                104,
                30,
                "Γ × state" if i == 8 else f"ũ{i + 1} × δ{i + 1}",
                r if i == 8 else b,
                15,
                True,
            )
            line((114, v), (176, v))
            op(145, v, "×", 12, r)
        u, v = reduce_tree(176, 60, 42, 59, 9, True)
        line((u + 10, v), (450, v), arrow=True)
        ff(450, v - 37, 74)
        line((473, v), (519, v), (519, 423), arrow=True, c=R, lw=2)
        label(438, 65, 244, "9-input adder tree", 16, True)
        label(444, 94, 240, "64 slices × 16 lanes", 15, True, B)
        cell(10, 423, 554, 34, "Block-32 rescale and quantizer", g, 16, True)
        bus(10, 491, 564, "Writeback   /   1024 B/cycle", B)
        t = 510
        u = 10
    else:
        for i in range(9):
            a = 54 + i * 69
            cell(
                a - 31,
                41,
                62,
                29,
                "Γ × S" if i == 8 else f"ũ{i + 1} × δ{i + 1}",
                r if i == 8 else b,
                13,
                True,
            )
            line((a, 70), (a, 106))
            op(a, 88, "×", 11, r)
        a, v = reduce_tree(54, 106, 69, 32, 9)
        line((a + 10, v), (645, v), arrow=True)
        label(190, 230, 332, "9-input adder tree", 16, True)
        ff(645, 180, 75)
        line((668, v), (708, v), arrow=True)
        cell(708, 207, 240, 47, "Block-32 rescale\nand quantizer", g, 15, True)
        bus(948, 238, 1150, "1024 B/cycle", B)
        label(1049, 202, 193, "Writeback", 14, True)
        u, t = 649, 48
    d = w - u - 12
    cell(u, t, d, 26, "Read–modify–write   /   one pass", b, 15, True)
    cell(
        u,
        t + 26,
        d,
        26,
        "64 slices   ·   1,024 lanes   ·   15,360 beats   ·   30.72 µs",
        WHITE,
        15,
        True,
    )
    cell(
        u,
        t + 52,
        d,
        26,
        "82 slices   ·   1,312 lanes   ·   12,000 beats   ·   24.00 µs",
        WHITE,
        15,
        True,
    )
    if not blue:
        label(
            906, 154, 480, "Closed-loop state update   ·   1 or 2 passes", 16, True, R
        )


def timing(y):
    frame(
        18,
        y,
        1164,
        207,
        "Commit exposure   /   next-round draft overlap   ·   time from launch (µs)",
        G,
        g,
    )
    x = 241
    for t in range(0, 151, 30):
        a = x + t * 4
        line((a, 53), (a, 194 if t in [0, 150] else 83), dash=True, c=A, lw=0.7)
        label(a, 43, 42, str(t), 13, True)
    for i, (name, value, fc, txt) in enumerate(
        [
            ("Seq-SRAM sync", 135.70, r, "4.42 passes   ·   135.70 µs exposed"),
            (
                "DeltaLog [59] periodic",
                27.86,
                amber,
                "27.86 µs exposed   ·   P95 = 46.09 µs",
            ),
            ("ResiSpec-CIM async", 30.72, g, "30.72 µs background commit"),
            ("Next DFlash-6L draft", 120, b, "120–145 µs"),
        ]
    ):
        v = 58 + i * 35
        label(119, v + 13, 220, name, 16, True)
        box(x, v, value * 4, 26, fc)
        if i == 3:
            box(x + 480, v, 100, 26, b, B, 1, "--")
        if i in (0, 3):
            label(x + value * 2, v + 13, value * 4, txt, 14, True)
        else:
            label(x + value * 4 + 192, v + 13, 376, txt, 15, True)
    cell(860, 48, 290, 46, "Mean exposed stall", g, 17, True)
    cell(860, 94, 290, 52, "0.697 µs", WHITE, 26, True, R)
    cell(860, 146, 290, 44, "40.0× reduction\nP50 = P95 = 0.0 µs", g, 15, True)


def gdn():
    begin(
        "Rank-k GDN transaction engine   |   Closed-loop state commit",
        "Interleaved 1R + 1W banks   →   prefix merger   →   parallel rank updates   →   quantized SRAM writeback",
        922,
    )
    memory(18, 84)
    merger(*(18, 394) if blue else (608, 84))
    lane(*(608, 84) if blue else (18, 397))
    origin(0, 0)
    if blue:
        line((305, 374), (305, 394), arrow=True, c=B, lw=2)
        line((592, 599), (608, 599), arrow=True, c=R, lw=2)
        line((608, 132), (592, 132), arrow=True, c=B, lw=2)
    else:
        line((592, 190), (608, 190), arrow=True, c=B, lw=2)
        line((900, 374), (900, 397), arrow=True, c=R, lw=2)
        line(
            (1168, 635),
            (1188, 635),
            (1188, 385),
            (200, 385),
            (200, 374),
            arrow=True,
            c=B,
            lw=1.5,
        )
    timing(698)
    finish("fig02_gdn_datapath")


def probe(x, y):
    frame(x, y, 574, 262, "nmp_po2_spill_arbiter_v5   /   Probe and bank mapping", B, b)
    grid(12, 42, 100, 58, 8, 4, g, G)
    line((112, 71), (136, 71), arrow=True)
    cell(
        136, 42, 205, 58, "1.0 MiB W4A8 probe\n4 layers   ·   Top-8 masks", g, 15, True
    )
    bus(341, 77, 429, "Masks", B)
    cell(429, 42, 133, 58, "Bit slice\n[16*b +: cap]", b, 15, True)
    line((496, 100), (496, 132), arrow=True, c=B)
    label(211, 114, 400, "E ∈ {64, 128, 256}   ·   No hardware CAM or LUT", 14, True)
    for i in range(16):
        cell(15 + 34 * i, 132, 34, 29, str(i), b if i % 2 else WHITE, 14, True)
    label(
        287,
        181,
        555,
        "Zero-LUT bit-slice bus   /   16 bank masks per width",
        15,
        True,
        B,
    )
    cell(
        12,
        201,
        550,
        48,
        "Offline CoAct DSATUR graph coloring\nTop-25% Po2 dual-home shadow map",
        amber,
        15,
        True,
    )


def arb(x, y):
    frame(
        x,
        y,
        574,
        262,
        "Two-level anti-conflict arbitration   /   Po2 and spill",
        A,
        amber,
    )
    for i in range(2):
        v = 43 + 47 * i
        cell(12, v, 104, 34, f"load[b{i + 1}]", b, 15, True)
        line((116, v + 17), (148, v + 17), (148, 84), (171, 84))
        line(
            (131, v + 17),
            (131, 35 if not i else 134),
            (252, 35 if not i else 134),
            (252, 65 if not i else 105),
            (274, 65 if not i else 105),
            arrow=True,
        )
    op(186, 84, ">", 15, amber)
    line((201, 84), (274, 84), arrow=True, c=A)
    mux(274, 41, 35, 87)
    line((309, 84), (351, 84), arrow=True)
    cell(
        351, 49, 210, 70, "Dual-home selector\nmin(load[b1], load[b2])", amber, 15, True
    )
    line((456, 119), (456, 142), (21, 142), (21, 159), arrow=True, c=A)
    cell(12, 159, 153, 49, "Normal-channel\ntail comparator", amber, 15, True)
    line((165, 184), (187, 184))
    op(206, 184, "≤", 18, r)
    line((224, 184), (246, 184), arrow=True)
    cell(
        246,
        159,
        315,
        49,
        "Spill M ≤ 2 stragglers\n4-channel DDR   ·   64 GB/s",
        b,
        15,
        True,
    )
    label(287, 234, 548, "Maximum bank depth reduced by 20.6%–22.2%", 18, True, R)


def stages(x, y):
    frame(x, y, 279, 282, "S1   /   16-bank reduction", B, b)
    label(139, 47, 265, "8 parallel widths   ·   LTP = 106/42", 14, True)
    grid(12, 64, 248, 21, 16, 1, b, B)
    u, v = reduce_tree(19.75, 85, 15.5, 31, 16, False, ">")
    line((u, v + 10), (u, 224), (136, 224), (136, 232))
    cell(9, 227, 92, 39, "Spill M", amber, 14, True)
    line((101, 246), (122, 246), arrow=True)
    op(136, 246, "−", 14, r)
    line((150, 246), (170, 246), arrow=True)
    cell(170, 227, 98, 39, "d_max(W)", b, 15, True)
    origin(x + 279, y)
    line((9, 0), (9, 282), dash=True, c=A)
    ff(4, 203, 73)
    line((0, 246), (4, 246))
    line((27, 246), (32, 246))
    frame(x + 311, y, 263, 282, "S2   /   Shift-add cost", G, g)
    label(132, 47, 252, "Physical cost   ·   LTP = 42", 15, True)
    for i, s in enumerate(["T_draft", "T_verify(d_max)", "T_exposed"]):
        v = 65 + i * 51
        cell(10, v, 133, 35, s, g, 14, True)
        line((143, v + 17), (174, v + 17))
    line((174, 82), (174, 133), (202, 133))
    op(174, 133, "+", 12)
    line((174, 184), (214, 184), (214, 133))
    op(214, 133, "+", 12)
    line((226, 133), (242, 133), (242, 242), (213, 242), arrow=True)
    cell(10, 221, 203, 42, "C(W) = sum of times", g, 15, True)
    label(216, 95, 75, "Shift", 14, True, G)


def surplus(x, y):
    frame(x, y, 574, 282, "S3   /   Surplus and gated tiebreak   ·   LTP = 42", R, r)
    ff(9, 67, 133)
    for i, s in enumerate(["Isotonic PAVA LUT\nE[A(W)]", "Shift-add\nλ · C(W)"]):
        v = 45 + i * 100
        line((32, v + 31), (51, v + 31), arrow=True)
        cell(51, v, 163, 62, s, b if not i else amber, 15, True)
        line((214, v + 31), (238, v + 31), (238, 126))
    op(238, 126, "−", 14, r)
    line((252, 126), (274, 126), arrow=True)
    box(274, 44, 35, 165, r)
    label(291, 127, 160, "Gated tiebreak", 15, True, rot=90)
    for i in range(8):
        line((309, 52 + i * 22), (333, 52 + i * 22))
    u, v = reduce_tree(333, 52, 22, 46, 8, True, ">")
    line((u + 10, v), (495, v), arrow=True)
    cell(495, 107, 70, 44, "W_opt", g, 15, True)
    label(497, 197, 140, "3-level binary argmax", 15, True)
    cell(
        10,
        221,
        554,
        47,
        "G(W) = E[A(W)] − λ · C(W)\nParallel gated tiebreak   ·   ε = 0.0 in lossless mode",
        r,
        15,
        True,
    )


def feedback(y):
    frame(
        18,
        y,
        1164,
        212,
        "Robbins–Monro dual update   /   24-bit uQ8.16 accumulator",
        R,
        r,
    )
    cell(12, 48, 213, 54, "Surplus error\neₜ = Aₜ − λₜ Cₜ", b, 17, True)
    line((225, 75), (255, 75), arrow=True)
    cell(255, 48, 206, 54, "Arithmetic right shift\n>> lr_shift = 10", amber, 16, True)
    line((461, 75), (502, 75), arrow=True)
    op(519, 75, "+", 17, r)
    line((536, 75), (565, 75), arrow=True)
    ff(565, 39, 73, 29)
    line((594, 75), (630, 75), arrow=True)
    line((610, 75), (610, 127), (519, 127), (519, 92), arrow=True, c=R, lw=1.55)
    label(556, 144, 127, "24-bit feedback", 14, True, R)
    for i, s in enumerate(
        ["[23:16]\n8b integer", "[15:8]\n8b Q8 fraction", "[7:0]\n8b guard"]
    ):
        u = 630 + 174 * i
        cell(u, 44, 174, 57, s, [b, g, r][i], 16, True)
        grid(u, 101, 174, 16, 8, 1, [b, g, r][i])
    line((891, 117), (891, 145), arrow=True, c=G, lw=2)
    label(896, 158, 460, "To S3   ·   Q8.8 price with [23:16]", 15, True, G)
    label(
        241, 135, 462, "Sub-LSB guard bits remove the [−0.5, 0.5) dead zone", 16, True
    )
    cell(
        12,
        176,
        1140,
        26,
        "Dual convergence   /   24-bit uQ8.16 reaches 203     |     16-bit uQ8.8 freezes at 103",
        WHITE,
        17,
        True,
        R,
    )


def raprism():
    begin(
        "Two-level bank arbitration   |   Multiplier-free ra_prism_v5_ctrl",
        "250 MHz   ·   3 cycles = 12.0 ns   ·   LTP = 106   ·   0.1294 mm²     |     W ∈ {2, 3, 4, 6, 8, 10, 12, 16}",
        903,
    )
    probe(18, 84)
    if blue:
        arb(18, 386)
        stages(608, 84)
        surplus(608, 386)
        origin(0, 0)
        line((290, 346), (290, 386), arrow=True, lw=2, c=B)
        line((592, 501), (600, 501), (600, 191), (608, 191), arrow=True, c=B, lw=2)
        line((1085, 366), (1085, 376), (628, 376), (628, 386), arrow=True, c=R, lw=2)
    else:
        arb(608, 84)
        stages(18, 374)
        surplus(608, 374)
        origin(0, 0)
        line((592, 195), (608, 195), arrow=True, c=B, lw=2)
        line((901, 346), (901, 360), (154, 360), (154, 374), arrow=True, c=B, lw=2)
        line((600, 374), (600, 656), dash=True, c=A)
        line((592, 514), (617, 514), arrow=True, c=R, lw=2)
    feedback(677)
    finish("fig05_raprism_circuit")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for blue in (False, True):
        system()
        gdn()
        raprism()

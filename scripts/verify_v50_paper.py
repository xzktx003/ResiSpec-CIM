#!/usr/bin/env python3
"""Verify ResiSpec-CIM v5.0 flagship paper structure, prose rules, figures, tables, refs & exact JSON parity."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
PAPER_PATH = ROOT / "docs/paper_resispec_cim_v50_zh.md"
EV_PATH = ROOT / "docs/evidence_v50.json"
FIG_DIR = ROOT / "docs/paper_figures_v50"


def count_cjk(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def main() -> None:
    if not PAPER_PATH.exists():
        raise FileNotFoundError(f"Missing {PAPER_PATH}")
    if not EV_PATH.exists():
        raise FileNotFoundError(f"Missing {EV_PATH}")

    md = PAPER_PATH.read_text(encoding="utf-8")
    ev = json.loads(EV_PATH.read_text(encoding="utf-8"))
    errors: List[str] = []

    # 1. CJK length gate >= 18,000
    cjk_n = count_cjk(md)
    if cjk_n < 18000:
        errors.append(f"CJK char count {cjk_n} < 18000")

    # 2. Zero Unicode em-dashes
    em_cnt = md.count("\u2014")
    if em_cnt > 0:
        errors.append(f"Found {em_cnt} forbidden Unicode em-dashes (U+2014)")

    # 2b. Zero Clover, stale pin counts, version history markers, or promotional prose
    if "clover" in md.lower():
        errors.append("Found forbidden 'Clover' reference in manuscript")
    if "56-pin" in md.lower() or "57-pin" in md.lower():
        errors.append("Stale 56-pin/57-pin text found; expected 204-pin")

    forbidden_version_tokens = [
        "v5.0",
        "p1 物理重构",
        "重构核心八问",
        "旧版",
        "原版面积修正",
        "v5_extensions",
        "legacy_optimistic_28nm",
        "morph",
        "act-gdn",
        "csp-frugal",
        "无亚稳态",
    ]
    md_lower = md.lower()
    for tok in forbidden_version_tokens:
        if tok in md_lower:
            errors.append(f"Forbidden version-history / legacy / unsafe token found: '{tok}'")

    p_label_hits = re.findall(r"\bP[0123](?:[-_]\d+)?\b", md)
    if p_label_hits:
        errors.append(f"Forbidden internal stage labels P0/P1/P2/P3 found: {p_label_hits[:5]}")

    hype_tokens = [
        "系统性碾压", "暴跌", "死死卡平", "稳稳消除", "灾难性降速", "顶会竞争力",
        "实打实", "硬核", "彻底根除", "100% 稳健全胜", "四重耦合物理墙深度解剖",
        "无懈可击", "无可挑剔", "纹丝不动", "碾压", "霸榜", "断崖式", "完胜",
        "遥遥领先", "惊人", "绝杀", "巨无霸", "猛涨", "斩去", "飙升", "冲刺",
        "值得注意", "需要指出的是", "需要强调的是",
    ]
    for tok in hype_tokens:
        if tok in md:
            errors.append(f"Non-academic / promotional prose token found: '{tok}'")

    # 3. Sequential Figure 1..16 & non-empty 300-DPI PNG checks
    fig_matches = re.findall(r"!\[图\s*(\d+)\s*[:：][^\]]*\]\(([^)]+)\)", md)
    fig_nums = [int(m[0]) for m in fig_matches]
    if fig_nums != list(range(1, 17)):
        errors.append(f"Expected sequential 图 1..16, got {fig_nums}")
    for idx_str, rel_path in fig_matches:
        p = ROOT / "docs" / rel_path.lstrip("./")
        if not p.exists():
            p = ROOT / rel_path.lstrip("./")
        if not p.exists() or p.stat().st_size < 10000:
            errors.append(f"Figure {idx_str} missing or tiny: {rel_path}")

    # 4. Sequential Table 1..16 & zero blank Markdown table cells
    tbl_titles = re.findall(r"(?:\*\*|^#+\s*)表\s*(\d+)\s*[:：]", md, flags=re.M)
    tbl_nums = [int(x) for x in tbl_titles]
    if tbl_nums != list(range(1, 17)):
        errors.append(f"Expected sequential 表 1..16, got {tbl_nums}")

    # Validate every Markdown table has zero blank cells
    lines = md.splitlines()
    i = 0
    tbl_blocks = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1].strip()):
            tbl_blocks += 1
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                if j != i + 1:
                    raw_cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                    if any(c == "" for c in raw_cells):
                        errors.append(f"Blank cell in table #{tbl_blocks} at line {j+1}: {lines[j]}")
                j += 1
            i = j
        else:
            i += 1
    if tbl_blocks < 16:
        errors.append(f"Expected at least 16 Markdown tables, found {tbl_blocks}")

    # 5. References >= 59, contiguous [1]..[N], [59] DeltaLog check, and every reference cited in text
    ref_sec_idx = md.find("## 参考文献")
    if ref_sec_idx == -1:
        errors.append("Missing '## 参考文献' section")
    else:
        ref_sec = md[ref_sec_idx:]
        body = md[:ref_sec_idx]
        if "DeltaLog" not in ref_sec or "2608.15533" not in ref_sec:
            errors.append("Missing required [59] DeltaLog (2608.15533) reference in bibliography")
        ref_ids = [int(x) for x in re.findall(r"^\[(\d+)\]\s+", ref_sec, flags=re.M)]
        if len(ref_ids) < 59:
            errors.append(f"Expected >= 59 references, found {len(ref_ids)}")
        elif ref_ids != list(range(1, len(ref_ids) + 1)):
            errors.append(f"References not contiguous 1..{len(ref_ids)}: {ref_ids}")
        uncited = [r for r in ref_ids if f"[{r}]" not in body and not re.search(rf"\[(\d+)\s*-\s*(\d+)\]", body)]
        # Also handle explicit list or ranges like [1-3] or [1, 2]
        cited_nums = set()
        for m in re.finditer(r"\[([0-9,\s\-–]+)\]", body):
            for part in m.group(1).split(","):
                part = part.strip()
                if re.match(r"^\d+$", part):
                    cited_nums.add(int(part))
                elif re.match(r"^(\d+)\s*[\-–]\s*(\d+)$", part):
                    a, b = map(int, re.split(r"[\-–]", part))
                    cited_nums.update(range(a, b + 1))
        missing_cites = [r for r in ref_ids if r not in cited_nums]
        if missing_cites:
            errors.append(f"Uncited references in body: {missing_cites[:10]}")

    # 6. Cross-check mandatory exact evidence values from docs/evidence_v50.json in paper prose/tables
    yosys = ev["dual_rtl_yosys_500mhz"]
    sched = yosys["ra_prism_v5_ctrl"]
    gdn_p = yosys["gdn_commit_1024lane_4cluster_projection"]
    hl = ev["headline_summary_lossless"]
    dz = ev["ablation_and_falsification"]["uq816_vs_uq88_deadzone_proof"]
    live = ev["quarantined_optional_pillar_b"]["live_bf16_forward_hook_audit"]
    hw = ev["e2e_hardware_signoff"]
    vp = hw["verilator_e2e_soc_parity"]
    hil = hw["live_qwen36_verilator_hil"]
    af = hw["asic_fpga_signoff_summary"]

    required_tokens = [
        f"{sched['ltp_gate_levels_reg2reg']}",
        f"{sched['critical_path_ns_est_28nm']:.3f}",
        f"{sched['dff_count']:,}" if sched["dff_count"] >= 1000 and f"{sched['dff_count']:,}" in md else f"{sched['dff_count']}",
        "15.00" if "15.00" in md else "15.0",
        "11.72",
        "30.72",
        "24.00",
        "4.5536",
        "197.78",
        "114.91",
        "0.2863",
        "512",
        "1312",
        "11808",
        "DeltaLog",
        "1279.58",
        "1703.00",
        "27.855",
        "2608.15533",
        "2603.09983",
        "https://github.com/xzktx003/ResiSpec-CIM",
        "32.87",
        "127.54",
        "3.9349",
        "21.8453",
        "195.5576" if "195.5576" in md else "195.56",
        "135.7890" if "135.7890" in md else "135.79",
        "204.8",
        "模型估计",
        f"{hl['qwen36_35b_a3b']['ar_fair_tps']:.2f}",
        f"{hl['qwen36_35b_a3b']['static_wstar_tps']:.2f}",
        f"{hl['qwen36_35b_a3b']['s1_stress_tps']:.2f}",
        f"{hl['qwen36_35b_a3b']['ours_fp8_lat_tok_per_j']:.2f}",
        f"{hl['qwen36_35b_a3b']['ours_fp8_lat_power_w']:.2f}",
        f"{hl['qwen36_35b_a3b']['ours_fp8_lat_tps']:.2f}",
        f"{hl['qwen3_30b_a3b']['ours_lat_tps']:.2f}",
        f"{dz['uQ8_8_final_q8']}",
        f"{dz['uQ8_16_final_q8']}",
        f"{live['qwen36_35b']['arms']['BankTieBreak_Balanced_e0025']['top1_greedy_match_pct']:.3f}" if f"{live['qwen36_35b']['arms']['BankTieBreak_Balanced_e0025']['top1_greedy_match_pct']:.3f}" in md else f"{live['qwen36_35b']['arms']['BankTieBreak_Balanced_e0025']['top1_greedy_match_pct']:.2f}",
        f"{next(r for r in vp['qwen36_35b_verilator_replay'] if r['config_name'] == 'Ours_v50_Lat_FP8_Async')['verilator_rtl_tps']:.2f}",
        f"{hil['exact_lossless_token_parity_pct']:.1f}%",
        f"{hil['mean_verilator_hil_tps']:.2f}",
        f"{af['nangate45_pnr_and_gdsii']['gdn_rankk_commit_v5']['fmax_mhz']:.2f}",
        f"{af['nangate45_pnr_and_gdsii']['resispec_soc_top_v5']['fmax_mhz']:.2f}",
        f"{af['multi_pdk_opensta']['asap7_7nm']['resispec_soc_top_v5']['fmax_mhz']:.2f}",
        f"{af['ecp5_85k_fpga']['resispec_soc_top_v5']['trellis_comb_used']}",
        f"{af['ecp5_85k_fpga']['resispec_soc_top_v5']['post_route_fmax_mhz']:.2f}",
    ]
    md_plain = md.replace(",", "")
    for tok in required_tokens:
        if tok not in md and tok not in md_plain:
            errors.append(f"Expected verified JSON metric token '{tok}' not found in paper")

    # 7. Ensure strict separation wording for Pillar B (must appear inside Section 7.5 / Quarantined block)
    if "无损" not in md or "可选有损" not in md:
        errors.append("Must explicitly distinguish 100% lossless ('无损') primary path from optional approximate ('可选有损') Pillar B")

    report = {
        "paper_path": str(PAPER_PATH),
        "cjk_chars": cjk_n,
        "em_dash_count": em_cnt,
        "figures_count": len(fig_nums),
        "tables_count": len(tbl_nums),
        "markdown_table_blocks": tbl_blocks,
        "references_count": len(ref_ids) if ref_sec_idx != -1 else 0,
        "errors": errors,
        "passed": len(errors) == 0,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()

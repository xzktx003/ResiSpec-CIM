#!/usr/bin/env python3
"""Switch any of the 16 canonical ResiSpec-CIM figures among multi-engine candidate variants (A/B/C/D, plus D2 for Figures 1 and 2)."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "docs/paper_figures_candidates"
ACTIVE_DIRS = [ROOT / "docs/paper_figures_v50", ROOT / "paper_latex/figures"]

SCHEMATIC_MAP = {
    "fig1_v50_unified_architecture": {
        "A": CAND / "agy_cad_hw/fig01_system_arch_cad",
        "B": CAND / "codex_hw/fig01_system_arch_codex_isscc_v1",
        "C": CAND / "codex_hw/fig01_system_arch_codex_jssc_v2",
        "D": CAND / "ai_schematics/fig01_system_arch_ai_g1",
        "D2": CAND / "ai_schematics/fig01_system_arch_ai_g1_proof",
    },
    "fig_hw_gdn_rankk_datapath": {
        "A": CAND / "agy_cad_hw/fig02_gdn_datapath_cad",
        "B": CAND / "codex_hw/fig02_gdn_datapath_codex_isscc_v1",
        "C": CAND / "codex_hw/fig02_gdn_datapath_codex_jssc_v2",
        "D": CAND / "ai_schematics/fig02_gdn_datapath_ai_g0",
        "D2": CAND / "ai_schematics/fig02_gdn_D/D2",
    },
    "fig_hw_raprism_po2_circuit": {
        "A": CAND / "agy_cad_hw/fig05_raprism_circuit_cad",
        "B": CAND / "codex_hw/fig05_raprism_circuit_codex_isscc_v1",
        "C": CAND / "codex_hw/fig05_raprism_circuit_codex_jssc_v2",
    },
}

DATA_STEMS = [
    "fig2_gdn_rankk_physics_and_partial_commit",
    "fig3_moe_skew_w4a8_probes_and_po2_conflicts",
    "fig4_dual_rtl_pipeline_and_uq816_convergence",
    "fig5_main_e2e_3models_pareto",
    "fig6_waterfall_16step_and_workload_widths",
    "fig7_falsification_ledger_and_seed51",
    "fig8_hardware_dse_sram_ctx_nmp",
    "fig9_area_energy_ee_breakdown",
    "fig10_quarantined_pillar_b_pareto",
    "fig11_soc_verilator_hil_waveforms_and_parity",
    "fig12_asic_gdsii_layout_pdk_sta_and_fpga",
    "fig13_gdn_numerical_fidelity_and_iso_area_all_nmp",
    "fig14_p1_tail_stall_ctrl_sensitivity_and_batch",
]

DATA_DIRS = {
    "A": CAND / "agy_isscc_vA",
    "B": CAND / "codex_vB",
    "C": CAND / "agy_dac_vC",
}


def apply_choice(stem: str, variant: str) -> None:
    variant = variant.upper()
    if stem in SCHEMATIC_MAP:
        src_base = SCHEMATIC_MAP[stem][variant]
    elif stem in DATA_STEMS:
        src_base = DATA_DIRS[variant] / stem
    else:
        raise ValueError(f"Unknown figure stem: {stem}")

    for out_dir in ACTIVE_DIRS:
        if not out_dir.exists():
            continue
        for ext in (".png", ".pdf"):
            sp = src_base.with_suffix(ext)
            if sp.exists():
                shutil.copy2(sp, out_dir / f"{stem}{ext}")
                print(f"[OK] {stem}{ext} <- {sp.relative_to(ROOT)} -> {out_dir.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Select candidate figure styles for ResiSpec-CIM.")
    parser.add_argument("--all-data", choices=["A", "B", "C"], help="Apply style A (ISSCC Classic), B (Codex JSSC), or C (DAC Shaded) to all 13 data/waveform/GDSII plots")
    parser.add_argument("--all-hw", choices=["A", "B", "C"], help="Apply style A (CAD Precision), B (Codex ISSCC v1), or C (Codex JSSC v2) to all 3 hardware schematics")
    parser.add_argument("--set", nargs=2, action="append", metavar=("STEM", "VARIANT"), default=[], help="Override a specific figure stem with variant A/B/C/D, or D2 for Figures 1 and 2")
    args = parser.parse_args()

    if args.all_hw:
        for s in SCHEMATIC_MAP:
            apply_choice(s, args.all_hw)
    if args.all_data:
        for s in DATA_STEMS:
            apply_choice(s, args.all_data)
    for stem, var in args.set:
        apply_choice(stem, var)


if __name__ == "__main__":
    main()

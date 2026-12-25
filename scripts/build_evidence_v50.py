#!/usr/bin/env python3
"""Compile single source of truth docs/evidence_v50.json from results/v50/exp1..11_*.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results/v50"
HW_RESULTS_DIR = ROOT / "results/v50_hw"
OUT_PATH = ROOT / "docs/evidence_v50.json"


def _load_hw(name: str) -> Dict[str, Any]:
    p = HW_RESULTS_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Missing v5.0 E2E hardware signoff output: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _load(name: str) -> Dict[str, Any]:
    p = RESULTS_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Missing v5.0 experiment output: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _index_by_name(rows: list[Dict[str, Any]], key: str = "config_name") -> Dict[str, Dict[str, Any]]:
    return {str(r[key]): r for r in rows}


def main() -> None:
    e1 = _load("exp1_draft_paradigm_and_gdn_physics.json")
    e2 = _load("exp2_moe_locality_and_w4a8_probes.json")
    e3 = _load("exp3_main_e2e_unified_3models.json")
    e4 = _load("exp4_unified_ablation_and_falsification.json")
    e5 = _load("exp5_hardware_dse_and_granularity.json")
    e6 = _load("exp6_macro_ee_and_area_breakdown.json")
    e7 = _load("exp7_pillar_b_live_model_pareto.json")
    e8 = _load("exp8_rtl_verification_and_sensitivity.json")
    e9 = _load("exp9_evidence_audit_summary.json")
    e10 = _load("exp10_p0_gdn_numerical_fidelity.json")
    e11 = _load("exp11_p0_p1_system_and_architectural_audit.json")
    hw_par = _load_hw("verilator_e2e_soc_parity.json")
    hw_hil = _load_hw("live_qwen36_verilator_hil.json")
    hw_sig = _load_hw("asic_fpga_signoff_summary.json")

    assert hw_par["dual_simulator_parity"]["parity_exact"] is True
    assert hw_par["dual_simulator_parity"]["mismatch_count"] == 0
    assert hw_hil["exact_lossless_token_parity_pct"] == 100.0 and hw_hil["total_verified_tokens"] >= 96
    assert hw_sig["nangate45_pnr_and_gdsii"]["resispec_soc_top_v5"]["post_route_drc_violations"] == 0
    assert hw_sig["nangate45_pnr_and_gdsii"]["gdn_rankk_commit_v5"]["post_route_drc_violations"] == 0
    assert hw_sig["ecp5_85k_fpga"]["resispec_soc_top_v5"]["bitstream_bytes"] > 0

    q36_map = _index_by_name(e3["qwen36_35b_a3b"]["configs"])
    q30_map = _index_by_name(e3["qwen3_30b_a3b"]["configs"])
    cl_map = _index_by_name(e3["clover_35b_a3b"]["configs"])

    yosys = e8["yosys_dual_rtl_synth"]
    sched_rtl = yosys["ra_prism_v5_ctrl"]

    for model_key, suite in [("q36", q36_map), ("q30", q30_map), ("clover", cl_map)]:
        r_lat = suite["Ours-v5.0-Lat (FP8-Exact)"]
        assert float(r_lat["tiebreak_eps"]) == 0.0 and float(r_lat["tiebreak_swap_pct"]) == 0.0, (
            f"{model_key} primary Ours-v5.0-Lat must be 100% lossless!"
        )
    assert sched_rtl["meets_500mhz_timing"] is True and sched_rtl["ltp_gate_levels_reg2reg"] <= 112
    assert e4["uq816_vs_uq88_deadzone_proof"]["uQ8_8_final_q8"] < e4["uq816_vs_uq88_deadzone_proof"]["uQ8_16_final_q8"]

    def _hl_entry(m_map: Dict[str, Dict[str, Any]], suite_raw: Dict[str, Any], has_mxfp6: bool = True) -> Dict[str, Any]:
        out = {
            "ar_tps": m_map["B1: AR (Static-W1)"]["throughput_tok_s"],
            "ar_energy_mj_tok": m_map["B1: AR (Static-W1)"]["energy_per_tok_mj"],
            "ar_tok_per_j": m_map["B1: AR (Static-W1)"]["tok_per_j"],
            "ar_power_w": m_map["B1: AR (Static-W1)"]["avg_power_w"],
            "ar_fair_tps": m_map["B1+: AR-Fair-SameHW"]["throughput_tok_s"],
            "ar_fair_energy_mj_tok": m_map["B1+: AR-Fair-SameHW"]["energy_per_tok_mj"],
            "ar_fair_tok_per_j": m_map["B1+: AR-Fair-SameHW"]["tok_per_j"],
            "ar_fair_power_w": m_map["B1+: AR-Fair-SameHW"]["avg_power_w"],
            "naive_w8_tps": m_map["B2: Naive-Static-W8"]["throughput_tok_s"],
            "b4pp_static_w8_tps": m_map["B4a++: Static-W8-Strongest"]["throughput_tok_s"],
            "b4pp_energy_mj_tok": m_map["B4a++: Static-W8-Strongest"]["energy_per_tok_mj"],
            "static_wstar_w": suite_raw["calibrated_w_star"],
            "static_wstar_tps": m_map["B4*: Static-W*-Recalibrated"]["throughput_tok_s"],
            "static_wstar_energy_mj_tok": m_map["B4*: Static-W*-Recalibrated"]["energy_per_tok_mj"],
            "fine_prism_tps": m_map["B7: Fine-PRISM-8T"]["throughput_tok_s"],
            "s1_stress_tps": m_map["S1: Stress-12p5MB-64GBs-Serial"]["throughput_tok_s"],
            "s1_stress_energy_mj_tok": m_map["S1: Stress-12p5MB-64GBs-Serial"]["energy_per_tok_mj"],
            "ours_fp8_lat_tps": m_map["Ours-v5.0-Lat (FP8-Exact)"]["throughput_tok_s"],
            "ours_lat_tps": m_map["Ours-v5.0-Lat (FP8-Exact)"]["throughput_tok_s"],
            "ours_fp8_lat_energy_mj_tok": m_map["Ours-v5.0-Lat (FP8-Exact)"]["energy_per_tok_mj"],
            "ours_lat_energy_mj_tok": m_map["Ours-v5.0-Lat (FP8-Exact)"]["energy_per_tok_mj"],
            "ours_fp8_lat_tok_per_j": m_map["Ours-v5.0-Lat (FP8-Exact)"]["tok_per_j"],
            "ours_fp8_lat_power_w": m_map["Ours-v5.0-Lat (FP8-Exact)"]["avg_power_w"],
            "ours_fp8_lat_area_mm2": m_map["Ours-v5.0-Lat (FP8-Exact)"]["area_mm2"],
            "ours_edp_tps": m_map["Ours-v5.0-EDP (FP8-Exact)"]["throughput_tok_s"],
            "ours_energy_tps": m_map["Ours-v5.0-Energy (FP8-Exact)"]["throughput_tok_s"],
            "ours_energy_mj_tok": m_map["Ours-v5.0-Energy (FP8-Exact)"]["energy_per_tok_mj"],
            "ours_frugal32_tps": m_map["Ours-v5.0-Frugal32"]["throughput_tok_s"],
            "ours_frugal32_tps_per_mm2": m_map["Ours-v5.0-Frugal32"]["area_efficiency_tps_per_mm2"],
            "ours_p2_db256_tps": m_map["Ours-v5.0-P2-32MB-DB256"]["throughput_tok_s"],
            "ours_p3_7nm_tps": m_map["Ours-v5.0-P3-7nm-320MB"]["throughput_tok_s"],
            "ours_p3_7nm_energy_mj_tok": m_map["Ours-v5.0-P3-7nm-320MB"]["energy_per_tok_mj"],
            "cis": suite_raw["paired_bootstrap_cis"],
        }
        if has_mxfp6 and "Ours-v5.0-MXFP6-Lat" in m_map:
            out["ours_mxfp6_lat_tps"] = m_map["Ours-v5.0-MXFP6-Lat"]["throughput_tok_s"]
            out["ours_mxfp6_lat_energy_mj_tok"] = m_map["Ours-v5.0-MXFP6-Lat"]["energy_per_tok_mj"]
            out["ours_mxfp6_lat_tok_per_j"] = m_map["Ours-v5.0-MXFP6-Lat"]["tok_per_j"]
            out["ours_mxfp6_lat_power_w"] = m_map["Ours-v5.0-MXFP6-Lat"]["avg_power_w"]
        return out

    evidence = {
        "meta": {
            "version": "ResiSpec-CIM Unified Architecture (Banked-1R1W & OpenSTA Calibrated)",
            "contract": (
                "All E2E/ablation/DSE numbers evaluated under V50UnifiedSimulator (non-silicon analytical/trace model estimate) "
                "using calibrated EvaCIM_SCR32_28nm density (3.9349 mm2/MiB CIM, 2.6899 mm2/MiB 6T, 3.0127 mm2/MiB Banked-1R1W, +15% routing), "
                "18.0 MiB CIM pool (fc.weight pinned + in-place 16-ch 3D-HB NMP draft for unpinned draft layers), "
                "OpenSTA-calibrated 64-slice GDN area (4.5536 mm2 logic / 0.875 W VCD), "
                "3 clock domains (250/400/500 MHz), explicit static+DRAM standby power, and strict separation of "
                "100% lossless primary path (tiebreak_eps=0.0) from optional quarantined BankTieBreak."
            ),
            "disclosure_boundary": (
                "Digital control/datapath modules (resispec_soc_top_v5, w4a8_probe_top8_v5, nmp_po2_spill_arbiter_v5, "
                "ra_prism_v5_ctrl, gdn_rankk_commit_v5) are verified in synthesizable Verilog-2005 with 0-mismatch Verilator "
                "parity, live CPU BF16 Qwen3.6 Verilator HIL (96/96=100.0% match), OpenROAD OpenSTA + empirical VCD power, "
                "NanGate45 GDSII (0 DRC), and ECP5-85K FPGA bitstream. 28nm/7nm 6T/MXFP-CIM macros, 3D-HB NMP, static leakage, "
                "and DFlash streaming pipelines represent calibrated non-silicon model estimates grounded in evacim SCR=32, "
                "ISSCC'26 MXFP-CIM, H2-LLM (ISCA'25), and real .safetensors headers (DFlash-6L=195.5576 MiB, DFlash2-5L=135.7890 MiB)."
            ),
            "audit_summary": e9,
        },
        "e2e_hardware_signoff": {
            "verilator_e2e_soc_parity": hw_par,
            "live_qwen36_verilator_hil": {k: v for k, v in hw_hil.items() if k != "prompts"} | {
                "prompts_summary": [
                    {k: pr[k] for k in ("workload", "prompt_id", "prompt_len", "generated_tokens", "token_exact_match", "matched_tokens", "rounds_count", "mean_accepted_per_round", "verilator_hil_tps", "pmu_500mhz")}
                    for pr in hw_hil["prompts"]
                ]
            },
            "asic_fpga_signoff_summary": hw_sig,
        },
        "dual_rtl_yosys_500mhz": yosys,
        "draft_weight_safetensors_ledger": e1["draft_weight_safetensors_ledger"],
        "gdn_rankk_physics": e1["gdn_physics_exact"],
        "gdn_partial_k_sweep_q36": e1["partial_accept_k_sweep"],
        "gdn_e2e_modes_q36": e1["e2e_gdn_commit_modes_q36"],
        "draft_paradigm_comparison": e1["draft_paradigm_comparison"],
        "coupled_trace_empirical_summary": e1["coupled_trace_empirical_summary"],
        "moe_skew_and_w4a8_probes": e2,
        "e2e_3models_unified": {
            "qwen36_35b_a3b": e3["qwen36_35b_a3b"],
            "qwen3_30b_a3b": e3["qwen3_30b_a3b"],
            "clover_35b_a3b": e3["clover_35b_a3b"],
            "seed51_holdout_validation_q36": e3["seed51_holdout_validation_q36"],
        },
        "headline_summary_lossless": {
            "qwen36_35b_a3b": _hl_entry(q36_map, e3["qwen36_35b_a3b"], has_mxfp6=True),
            "qwen3_30b_a3b": _hl_entry(q30_map, e3["qwen3_30b_a3b"], has_mxfp6=False),
            "clover_35b_a3b": _hl_entry(cl_map, e3["clover_35b_a3b"], has_mxfp6=True),
        },
        "ablation_and_falsification": e4,
        "hardware_dse": e5,
        "macro_ee_and_area": e6,
        "quarantined_optional_pillar_b": e7,
        "multipass_q7_error_sweep_k1_16": e8["multipass_q7_error_sweep_k1_16"],
        "p0_gdn_numerical_fidelity": e10,
        "p0_p1_system_audit": e11,
    }

    OUT_PATH.write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    print(json.dumps(evidence["headline_summary_lossless"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

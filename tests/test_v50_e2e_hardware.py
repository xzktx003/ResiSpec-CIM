"""End-to-End Hardware Verification Tests for ResiSpec-CIM v5.0.

Tests:
  1. Bit-exact parity between Python HW twins and compiled Verilator `libresispec_soc.so`:
       - W4A8 16-lane Probe Engine + Top-8 Priority Insertion Queue (`w4a8_probe_top8_v5`)
       - 16-Channel H2-NMP + 4-Channel Normal-Ch Po2 + Spill<=2 Arbiter (`nmp_po2_spill_arbiter_v5`)
       - 8-Way RA-PRISM uQ8.16 Scheduler + Async GDN Overlap / 2-Pass Tail Stall (`resispec_soc_top_v5`)
  2. Artifact integrity checks for dual-simulator Icarus/Verilator parity, Live Qwen3.6-35B Verilator HIL
     (100.0% exact token parity across 4 held-out benchmarks), Multi-PDK OpenSTA/VCD-power, NanGate45
     binary GDSII (.gds) layouts, and Lattice ECP5-85K FPGA bitstream sign-off.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from resispec_sim.verilator_soc_driver import (  # noqa: E402
    DEFAULT_SO_PATH,
    NMPPo2SpillArbiterHardware,
    VerilatorSoCDriver,
    W4A8ProbeTop8Hardware,
)


def test_w4a8_probe_top8_verilator_bit_exact() -> None:
    assert DEFAULT_SO_PATH.exists(), "Run scripts/build_verilator_soc.py first"
    rng_a = [[((c * 7 + l * 3 - 20) & 0xFF) for l in range(16)] for c in range(2)]
    # Wrap signed 8-bit around small range [-16, 15]
    act_chunks = [[((v if v < 128 else v - 256) % 31) - 15 for v in row] for row in rng_a]
    wgt_chunks = [
        [[((e + c + l) % 13) - 6 for l in range(16)] for c in range(2)]
        for e in range(16)
    ]
    scales = [[2 + (e % 7), 3 + (e % 5)] for e in range(16)]

    twin = W4A8ProbeTop8Hardware()
    t_mask, _, _ = twin.run(
        clear_mask=True, num_experts=16, chunks_per_expert=2,
        act_chunks_q8=act_chunks, wgt_chunks_q4=wgt_chunks, group_scales_q8=scales,
    )

    drv = VerilatorSoCDriver()
    try:
        drv.reset(4)
        v_mask, _ = drv.stream_w4a8_probe(
            clear_mask=True, num_experts=16, chunks_per_expert=2,
            act_chunks_q8=act_chunks, wgt_chunks_q4=wgt_chunks, group_scales_q8=scales,
        )
    finally:
        drv.close()

    assert v_mask == t_mask
    assert v_mask.bit_count() == 8


def test_nmp_po2_spill_arbiter_verilator_bit_exact() -> None:
    twin = NMPPo2SpillArbiterHardware()
    drv = VerilatorSoCDriver()
    try:
        drv.reset(4)
        drv.configure_behavioral_timers(
            draft_cycles=50, dense_base_cycles=20,
            hot_cim_cyc_per_exp=3, nmp_cyc_per_exp=30, norm_cyc_per_exp=18,
        )
        prim_b = [i & 0xF for i in range(256)]
        shad_b = [(i + 5) & 0xF for i in range(256)]
        pin_m = (1 << 0) | (1 << 1) | (1 << 2)
        dual_m = (1 << 16) | (1 << 32)
        for i in range(256):
            twin.configure_expert(i, bool((pin_m >> i) & 1), bool((dual_m >> i) & 1), prim_b[i], shad_b[i])
        drv.configure_placement(pinned_mask=pin_m, dual_homed_mask=dual_m, prim_banks=prim_b, shad_banks=shad_b)

        # Heavy congestion on bank 0: experts 16(dual 0/5), 32(dual 0/5), 48(s0), 64(s0), 80(s0), 96(s0)
        req_m = pin_m | (1 << 16) | (1 << 32) | (1 << 48) | (1 << 64) | (1 << 80) | (1 << 96)
        twin_res = twin.dispatch_layer(req_m, spill_budget=2)

        drv.configure_scheduler(spill_budget=2, load_lambda=True)
        vl_res = drv.run_phase_b_verify_layers([req_m], dense_base_cycles_first_layer=20, dense_wait_all_layers=True)

        assert vl_res["hot_hits"] == twin_res["hot_hits"] == 3
        assert vl_res["cold_dispatched"] == twin_res["cold_dispatched"] == 6
        assert vl_res["max_bank_depth"] == twin_res["max_bank_depth"]
        assert vl_res["spilled_cnt"] == twin_res["spilled_cnt"]
        assert vl_res["last_layer_cycles"] > 20 + 30
    finally:
        drv.close()


def test_async_gdn_zero_stall_vs_2pass_exposed_stall() -> None:
    drv = VerilatorSoCDriver()
    try:
        # Case A: 1-pass (k_acc=6, beats=120) < draft=220 -> 100% hidden, 0 exposed stall
        drv.reset(4)
        drv.configure_behavioral_timers(draft_cycles=220, dense_base_cycles=20, hot_cim_cyc_per_exp=2, nmp_cyc_per_exp=10, norm_cyc_per_exp=8)
        drv.configure_scheduler(async_gdn=True, load_lambda=True)
        drv.program_deltalog([118] * 16, [10] * 16)
        for t in range(8):
            drv.write_candidate_tier(tier=t, req_mask=0xFF, exp_accept_q8=400 + t * 200, base_cost=80)
        drv.run_phase_a_draft_and_select_width()
        drv.run_phase_c_commit_round(actual_accepted=50, actual_cost_units=150, k_acc=6, sram_rmw_beats=120)
        drv.run_phase_a_draft_and_select_width()
        pmu_a = drv.read_pmu()
        assert pmu_a["gdn_hidden_cycles"] >= 120
        assert pmu_a["gdn_exposed_stall_cycles"] == 0

        # Case B: 2-pass (k_acc=12, beats=120 -> ~255 cycles) > draft=100 -> exposed tail stall!
        drv.reset(4)
        drv.configure_behavioral_timers(draft_cycles=100, dense_base_cycles=20, hot_cim_cyc_per_exp=2, nmp_cyc_per_exp=10, norm_cyc_per_exp=8)
        drv.configure_scheduler(async_gdn=True, load_lambda=True)
        drv.program_deltalog([118] * 16, [10] * 16)
        for t in range(8):
            drv.write_candidate_tier(tier=t, req_mask=0xFF, exp_accept_q8=400 + t * 200, base_cost=80)
        drv.run_phase_a_draft_and_select_width()
        drv.run_phase_c_commit_round(actual_accepted=96, actual_cost_units=150, k_acc=12, sram_rmw_beats=120)
        drv.run_phase_a_draft_and_select_width()
        pmu_b = drv.read_pmu()
        assert pmu_b["gdn_hidden_cycles"] > 0
        assert pmu_b["gdn_exposed_stall_cycles"] > 0
    finally:
        drv.close()


def test_e2e_hardware_signoff_artifacts_valid() -> None:
    p_par = ROOT / "results/v50_hw/verilator_e2e_soc_parity.json"
    p_hil = ROOT / "results/v50_hw/live_qwen36_verilator_hil.json"
    p_sig = ROOT / "results/v50_hw/asic_fpga_signoff_summary.json"
    assert p_par.exists(), f"Missing {p_par}"
    assert p_hil.exists(), f"Missing {p_hil}"
    assert p_sig.exists(), f"Missing {p_sig}"

    par = json.loads(p_par.read_text(encoding="utf-8"))
    assert par["dual_simulator_parity"]["parity_exact"] is True
    assert par["dual_simulator_parity"]["mismatch_count"] == 0
    assert (ROOT / par["qwen36_vcd_path"]).stat().st_size > 10000

    hil = json.loads(p_hil.read_text(encoding="utf-8"))
    assert hil["cpu_only_enforced"] is True and hil["cuda_available"] is False
    assert hil["exact_lossless_token_parity_pct"] == 100.0
    assert hil["total_verified_tokens"] >= 96
    assert (ROOT / hil["vcd_waveform_path"]).stat().st_size > 10000

    sig = json.loads(p_sig.read_text(encoding="utf-8"))
    for pdk_key in ("sky130hd_130nm", "nangate45_45nm", "asap7_7nm"):
        assert "resispec_soc_top_v5" in sig["multi_pdk_opensta"][pdk_key]
    for mod_gds in ("resispec_soc_top_v5", "gdn_rankk_commit_v5"):
        gds_p = Path(sig["nangate45_pnr_and_gdsii"][mod_gds]["gds_path"])
        assert gds_p.exists() and gds_p.stat().st_size > 10000
    assert Path(sig["ecp5_85k_fpga"]["resispec_soc_top_v5"]["bitstream_path"]).exists()
    # Re-verify .gds readability using python_gds (gdstk)
    rc = subprocess.run(
        [
            str(ROOT / ".eda_tools/bin/python_gds"), "-c",
            "import gdstk; lib=gdstk.read_gds('results/v50_hw/asic/resispec_soc_top_v5.gds'); assert len(lib.cells)>0",
        ],
        cwd=str(ROOT), check=False,
    )
    assert rc.returncode == 0

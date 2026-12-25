"""Unit and integration verification tests for unified ResiSpec-CIM v5.0 RTL, GDN state commit, and simulator."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from resispec_sim import (
    QWEN3_30B_A3B_SPEC,
    QWEN36_35B_SPEC,
    TIERS_8WAY,
    bootstrap_micro_and_macro_ci,
)
from resispec_sim.physical_draft_hierarchy import (
    DENSITY_PROFILES,
    audit_draft_safetensors,
    compute_physical_area_and_static_power,
)
from resispec_sim.v50_unified_sim import (
    GDNRankKCommitV5Hardware,
    RAPRISMv5HardwareController,
    V50SystemConfig,
    V50UnifiedSimulator,
    bank_conflict_256_v5_hw,
    congestion_tiebreak_unit_v5_hw,
    eval_v50_gdn_commit,
    gdn_rankk_replay_mac16_v5_hw,
    tier_cost_stage2_v5_hw,
    tier_depth_stage1_v5_hw,
    tier_surplus_stage3_v5_hw,
)

YOSYS_BIN = ROOT / ".venv/bin/yowasp-yosys"
YOSYS_V50_JSON = ROOT / "results/v50/yosys_v50_dual_rtl_synth.json"
Q36_TRACE = ROOT / "data/real_coupled_dflash_qwen36_35b.npz"
Q30_TRACE = ROOT / "data/real_coupled_dflash_qwen3_30b.npz"
BENCH_JSON = ROOT / "data/consolidated_spec_benchmarks.json"


def test_ra_prism_v5_rtl_bit_exact_and_uq816_unbiased_accumulator() -> None:
    """Verify Yosys eval bit-exact match on ra_prism_v5_ctrl submodules + uQ8.16 sub-LSB accumulation."""
    # 1. Verify uQ8.16 accumulates sub-LSB Robbins-Monro steps where uQ8.8 stalls in truncation deadzone
    ctrl_u16 = RAPRISMv5HardwareController(lambda_init_q8=64, lr_shift=10, use_uq816=True)
    ctrl_u8 = RAPRISMv5HardwareController(lambda_init_q8=64, lr_shift=10, use_uq816=False)
    for _ in range(400):
        # err_q16 = (8 << 16) - ((lam_q8 * 10) << 8) > 0, but (err_q16 >> 18) == 0 whereas (err_q16 >> 10) > 0!
        ctrl_u16.step(
            eval_valid=False, pinned_mask=0, req_masks=[0]*8, exp_accept_q8s=[0]*8,
            base_costs=[10]*8, cost_per_hot=0, cost_per_cold=0, cost_per_conflict=0,
            commit_valid=True, actual_accepted=8, actual_cost_units=10,
        )
        ctrl_u8.step(
            eval_valid=False, pinned_mask=0, req_masks=[0]*8, exp_accept_q8s=[0]*8,
            base_costs=[10]*8, cost_per_hot=0, cost_per_cold=0, cost_per_conflict=0,
            commit_valid=True, actual_accepted=8, actual_cost_units=10,
        )
    assert ctrl_u8.lambda_q8 == 103, "Expected uQ8.8 truncation deadzone stall well below fixed point 204"
    assert ctrl_u16.lambda_q8 >= 195, "uQ8.16 must eliminate sub-LSB truncation deadzone and converge near 204"

    # 2. Verify gated tiebreak strictly disabled when tiebreak_enable=False
    cold_val = (0x00FF) | (0x001F << 16) | (0x0007 << 32) | (0x0001 << 48)
    tot_c, max_b, depths, cong_m = bank_conflict_256_v5_hw(cold_val)
    assert tot_c == 17 and max_b == 8
    assert not congestion_tiebreak_unit_v5_hw(False, cong_m, depths, 0, False, 18, 3, False, 15, 6)
    assert congestion_tiebreak_unit_v5_hw(True, cong_m, depths, 0, False, 18, 3, False, 15, 6)

    if YOSYS_BIN.exists():
        # Stage 1 Po2 + Spillover + Congestion mask
        req_m = (1 << 255) | (1 << 17) | (1 << 16) | 0x0FF
        pin_m = 0x01
        dual_m = 1 << 16
        hot_sw, cold_tot_sw, conf_tot_sw, cong_sw, deps_sw = tier_depth_stage1_v5_hw(
            req_m, pin_m, dual_m, spill_budget=1, extra_cold=9, extra_conf=3
        )
        ys_s1 = (
            f"read_verilog {ROOT / 'rtl/ra_prism_v5_ctrl.v'}; "
            "prep -top tier_depth_stage1_v5 -flatten; "
            f"eval -set req_mask 256'h{req_m:064x} -set pinned_mask 256'h{pin_m:064x} "
            f"-set dual_homed_mask 256'h{dual_m:064x} -set spill_budget 3'd1 "
            "-set extra_cold 8'd9 -set extra_conf 8'd3 "
            "-show hot_cnt_out -show cold_total_out -show conf_total_out -show cong_mask_16_out"
        )
        proc_s1 = subprocess.run([str(YOSYS_BIN), "-p", ys_s1], capture_output=True, text=True, check=True)
        assert f"9'{hot_sw:09b}" in proc_s1.stdout
        assert f"10'{cold_tot_sw:010b}" in proc_s1.stdout
        assert f"9'{conf_tot_sw:09b}" in proc_s1.stdout
        assert f"16'{cong_sw:016b}" in proc_s1.stdout

        # Stage 2 cost + Stage 3 surplus
        hw_c = tier_cost_stage2_v5_hw(hot_sw, cold_tot_sw, conf_tot_sw, 120, 2, 10, 28)
        surp = tier_surplus_stage3_v5_hw(1536, hw_c, 72)
        ys_s23 = (
            f"read_verilog {ROOT / 'rtl/ra_prism_v5_ctrl.v'}; "
            "prep -top tier_cost_stage2_v5 -flatten; "
            f"eval -set hot_cnt 9'd{hot_sw} -set cold_total 10'd{cold_tot_sw} -set conf_total 9'd{conf_tot_sw} "
            "-set base_cost_units 16'd120 -set cost_per_hot 8'd2 -set cost_per_cold 8'd10 -set cost_per_conflict 8'd28 "
            "-show hw_cost_units"
        )
        proc_s2 = subprocess.run([str(YOSYS_BIN), "-p", ys_s23], capture_output=True, text=True, check=True)
        assert f"16'{hw_c:016b}" in proc_s2.stdout

        # Gated congestion_tiebreak_unit_v5 (enable=0 vs enable=1)
        depths_flat = 0
        for b, d in enumerate(deps_sw):
            depths_flat |= (d & 0x1F) << (5 * b)
        for en_bit in (0, 1):
            py_sw = congestion_tiebreak_unit_v5_hw(bool(en_bit), cong_sw, deps_sw, 0, False, 18, 3, False, 15, 6)
            ys_tb = (
                f"read_verilog {ROOT / 'rtl/ra_prism_v5_ctrl.v'}; "
                "prep -top congestion_tiebreak_unit_v5 -flatten; "
                f"eval -set tiebreak_enable 1'b{en_bit} -set congested_bank_mask_16 16'h{cong_sw:04x} "
                f"-set bank_depths_flat 80'h{depths_flat:020x} "
                "-set tail_bank 4'd0 -set tail_is_pinned 1'b0 -set tail_weight_q8 8'd18 "
                "-set alt_bank 4'd3 -set alt_is_pinned 1'b0 -set alt_weight_q8 8'd15 "
                "-set eps_q8 8'd6 -show tb_do_swap"
            )
            proc_tb = subprocess.run([str(YOSYS_BIN), "-p", ys_tb], capture_output=True, text=True, check=True)
            assert f"1'{int(py_sw)}" in proc_tb.stdout


def test_gdn_rankk_commit_v5_multipass_and_q7_bound() -> None:
    """Verify multi-pass closed Rank-k hardware controller across k=0..16, dual-bank mode, and Yosys MAC16."""
    rng = np.random.default_rng(2026)
    alpha_q7 = [int(round(a * 128.0)) for a in rng.uniform(0.90, 0.99, size=16)]
    u_q7 = [int(x) for x in rng.integers(-28, 29, size=16)]
    k_q7 = [[[int(x) for x in rng.integers(-30, 31, size=16)] for _ in range(4)] for _ in range(16)]
    s_init = [[int(x) for x in rng.integers(-35, 36, size=16)] for _ in range(4)]

    for k in (0, 1, 4, 8, 9, 12, 15, 16):
        hw_single = GDNRankKCommitV5Hardware(dual_bank_mode=False, sram_rmw_beats=15360)
        b0 = [list(row) for row in s_init]
        res = hw_single.commit(
            w_ver=16, k_acc=k, alpha_log_q7=alpha_q7, u_log_q7=u_q7,
            k_vecs_q7=k_q7, state_bank0_q7=b0,
        )
        if k == 0:
            assert res["commit_cycles"] == 1 and res["num_passes"] == 0
        else:
            exp_passes = (k + 7) >> 3
            assert res["num_passes"] == exp_passes
            assert res["commit_cycles"] == 1 + k + exp_passes * (15360 + 1)

        # Compare multi-pass fused state vs sequential Q7 recurrence
        s_seq = [list(row) for row in s_init]
        for step in range(k):
            a_f = alpha_q7[step]
            for r in range(4):
                for c in range(16):
                    v = ((s_seq[r][c] * a_f) >> 7) + ((u_q7[step] * k_q7[step][r][c]) >> 7)
                    s_seq[r][c] = max(-128, min(127, v))
        max_diff = max(abs(b0[r][c] - s_seq[r][c]) for r in range(4) for c in range(16))
        lsb_bound = 6 if k <= 8 else 9
        assert max_diff <= lsb_bound, f"Q7 divergence at k={k}: {max_diff} LSB (bound={lsb_bound})"

    # Dual-bank 1-cycle swap ONLY when k == w_ver or k == 0; partial k < w_ver executes full multi-pass
    hw_dual = GDNRankKCommitV5Hardware(dual_bank_mode=True, sram_rmw_beats=15360)
    b0_d = [list(row) for row in s_init]
    b1_d = [list(row) for row in s_init]
    r_full = hw_dual.commit(w_ver=16, k_acc=16, alpha_log_q7=alpha_q7, u_log_q7=u_q7, k_vecs_q7=k_q7, state_bank0_q7=b0_d, state_bank1_q7=b1_d)
    assert r_full["commit_cycles"] == 1 and r_full["ptr_swap_1cyc"] is True and r_full["commit_mode"] == 0b01
    r_part = hw_dual.commit(w_ver=16, k_acc=12, alpha_log_q7=alpha_q7, u_log_q7=u_q7, k_vecs_q7=k_q7, state_bank0_q7=b0_d, state_bank1_q7=b1_d)
    assert r_part["num_passes"] == 2 and r_part["ptr_swap_1cyc"] is False and r_part["commit_cycles"] == 1 + 12 + 2 * 15361

    if YOSYS_BIN.exists():
        s_old = [int(x) for x in rng.integers(-60, 61, size=16)]
        s_old[0], s_old[1] = 120, -120
        u_8 = [int(x) for x in rng.integers(-40, 41, size=8)]
        u_8[0] = 64
        k_8 = [[int(x) for x in rng.integers(-40, 41, size=16)] for _ in range(8)]
        k_8[0][0], k_8[0][1] = 64, -64
        py_mac = gdn_rankk_replay_mac16_v5_hw(s_old, 112, u_8, k_8, enable_gamma=True)
        s_old_hex = sum((s_old[c] & 0xFF) << (8 * c) for c in range(16))
        u_hex = sum((u_8[p] & 0xFF) << (8 * p) for p in range(8))
        k_hex = sum((k_8[p][c] & 0xFF) << (8 * (p * 16 + c)) for p in range(8) for c in range(16))
        exp_new = sum((py_mac[c] & 0xFF) << (8 * c) for c in range(16))
        ys_mac = (
            f"read_verilog {ROOT / 'rtl/gdn_rankk_commit_v5.v'}; "
            "prep -top gdn_rankk_replay_mac16_v5 -flatten; "
            f"eval -set s_old_q7_flat 128'h{s_old_hex:032x} -set gamma_q7 8'd112 "
            f"-set u_tilde_q7_flat 64'h{u_hex:016x} -set k_vec_q7_flat 1024'h{k_hex:0256x} "
            "-set enable_gamma 1'b1 -show s_new_q7_flat"
        )
        proc = subprocess.run([str(YOSYS_BIN), "-p", ys_mac], capture_output=True, text=True, check=True)
        assert f"128'{exp_new:0128b}" in proc.stdout


def test_exact_gdn_capacities_and_commit_latencies() -> None:
    """Verify exact FP8, MXFP6+E8M0 storage vs compute separation, 1R1W vs 1RW SRAM ports, and OpenSTA area."""
    assert YOSYS_V50_JSON.exists(), "Run scripts/run_yosys_v50_synth.py first"
    yp = json.loads(YOSYS_V50_JSON.read_text(encoding="utf-8"))
    proj = yp["gdn_commit_1024lane_4cluster_projection"]

    assert yp["ra_prism_v5_ctrl"]["ltp_gate_levels_reg2reg"] <= 112
    assert yp["ra_prism_v5_ctrl"]["meets_500mhz_timing"] is True
    assert proj["opensta_28nm_area_mm2"] == pytest.approx(4.5536, abs=1e-4)
    assert proj["fp8_single_state_mib"] == pytest.approx(15.0, abs=1e-4)
    assert proj["fp8_rmw_beats_per_pass"] == 15360
    assert proj["fp8_single_pass_lat_us_at_500mhz"] == pytest.approx(30.720, abs=1e-3)
    # MXFP6+E8M0 occupies 11.7188 MiB storage, leaving 9.4102 MiB KV, yet still takes 30.720 us on fixed 1,024 lanes
    assert proj["mxfp6_single_state_mib"] == pytest.approx(11.7188, abs=1e-4)
    assert proj["mxfp6_rmw_beats_per_pass"] == 15360
    assert proj["mxfp6_single_pass_lat_us_at_500mhz"] == pytest.approx(30.720, abs=1e-3)
    assert proj["mxfp6_1312lane_pass_lat_us_at_500mhz"] == pytest.approx(24.000, abs=1e-3)
    assert proj["fp8_single_state_mib"] + proj["deltalog_fifo_mib"] + proj["fp8_24mb_hybrid_kv_mib"] == pytest.approx(24.0, abs=1e-3)
    assert proj["mxfp6_single_state_mib"] + proj["deltalog_fifo_mib"] + proj["mxfp6_24mb_hybrid_kv_mib"] == pytest.approx(24.0, abs=1e-3)
    assert proj["dual_bank_33mb_total_mib"] == pytest.approx(32.8711, abs=1e-3)

    # Partial k=5 FP8 sync = 1 pass (>30.72 us under 1R1W; >61.44 us under 1RW-6T); k=12 = 2 passes
    l5, _, p5 = eval_v50_gdn_commit("rankk_fp8_24mb_sync", 30, 16, 5, yp)
    l5_1rw, _, p5_1rw = eval_v50_gdn_commit("rankk_fp8_24mb_sync", 30, 16, 5, yp, gdn_sram_port_mode="single_port_1rw_6t")
    l12, _, p12 = eval_v50_gdn_commit("rankk_fp8_24mb_sync", 30, 16, 12, yp)
    l5_mx, e5_mx, p5_mx = eval_v50_gdn_commit("rankk_mxfp6_24mb_async", 30, 16, 5, yp, draft_overlap_ns=0.0)
    l5_mx_wide, _, p5_mx_wide = eval_v50_gdn_commit("rankk_mxfp6_1312lane_async", 30, 16, 5, yp, draft_overlap_ns=0.0)
    _, e5_fp8, _ = eval_v50_gdn_commit("rankk_fp8_24mb_async", 30, 16, 5, yp, draft_overlap_ns=0.0)
    assert p5 == 1 and l5 > 30720.0
    assert p5_1rw == 1 and l5_1rw > 61440.0
    assert p12 == 2 and l12 > 61440.0
    assert p5_mx == 1 and 30720.0 < l5_mx < 31200.0 and e5_mx < e5_fp8
    assert p5_mx_wide == 1 and 24000.0 < l5_mx_wide < 24500.0


@pytest.mark.skipif(not Q36_TRACE.exists() or not BENCH_JSON.exists(), reason="Real coupled Qwen3.6 trace missing")
def test_v50_unified_lossless_beats_fair_static_w8_and_uses_real_probes() -> None:
    """Verify primary 100% lossless Ours-v5.0-Exact (P1 18 MiB) consumes real W4A8 probes and beats AR-Fair & Static-W8."""
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    for spec, trace_p, amode in [
        (QWEN36_35B_SPEC, Q36_TRACE, "qwen36_dflash_b16"),
        (QWEN3_30B_A3B_SPEC, Q30_TRACE, "qwen3_30b_dflash_b16"),
    ]:
        sim = V50UnifiedSimulator(arch=spec, trace_path=trace_p, consolidated_benchmarks=bench, dataset_label=spec.name)
        assert sim.has_coupled_dflash is True
        assert sim.has_real_probes is True
        cfg_ar = V50SystemConfig(
            name="AR", draft_paradigm="none", max_draft_w=1, pinning_policy="none",
            bank_policy="modulo_default", use_dual_mode_gdn_sram=False, scheduler_policy="ar",
            tiers=TIERS_8WAY, weight_pool_mib=0.0,
        )
        cfg_ar_fair = V50SystemConfig(
            name="AR-Fair-SameHW", draft_paradigm="none", max_draft_w=1,
            pinning_policy="entropy_nonuniform", bank_policy="po2_coact_graph_coloring",
            shadow_replication_ratio=0.25, spill_budget=2, use_dual_mode_gdn_sram=True,
            scheduler_policy="ar", tiers=TIERS_8WAY, weight_pool_mib=18.0,
        )
        dp = "dflash_6l" if spec.num_gdn_layers > 0 else "dflash2"
        gdn = "rankk_fp8_24mb_async" if spec.num_gdn_layers > 0 else "offchip_dram"
        cfg_b4pp = V50SystemConfig(
            name="Static-W8-B4a++", draft_paradigm=dp,
            max_draft_w=16, weight_pool_mib=18.0, bank_policy="po2_coact_graph_coloring",
            shadow_replication_ratio=0.25, spill_budget=2, scheduler_policy="static", static_width=8,
            tiers=TIERS_8WAY, gdn_state_mode=gdn,
        )
        cfg_ours = V50SystemConfig(
            name="Ours-v5.0-Exact", draft_paradigm=dp,
            max_draft_w=16, weight_pool_mib=18.0, bank_policy="po2_coact_graph_coloring",
            shadow_replication_ratio=0.25, spill_budget=2, scheduler_policy="ra_prism_lat",
            tiers=TIERS_8WAY, probe_quant_mode="w4a8", gdn_state_mode=gdn, tiebreak_eps=0.0,
        )
        r_ar = sim.evaluate_v50(cfg_ar, accept_mode=amode)
        r_ar_fair = sim.evaluate_v50(cfg_ar_fair, accept_mode=amode)
        r_b4 = sim.evaluate_v50(cfg_b4pp, accept_mode=amode)
        r_ou = sim.evaluate_v50(cfg_ours, accept_mode=amode)

        assert r_ou.tiebreak_swap_pct == 0.0
        assert r_ou.density_profile == "EvaCIM_SCR32_28nm"
        assert r_ou.draft_exec_mode == "inplace_3dhb_dram_nmp"
        assert r_ou.throughput_tok_s > r_ar_fair.throughput_tok_s > r_ar.throughput_tok_s
        assert r_ou.energy_per_tok_mj < r_ar_fair.energy_per_tok_mj
        assert r_ou.throughput_tok_s > r_b4.throughput_tok_s
        ci_b4 = bootstrap_micro_and_macro_ci(r_ou, r_b4, metric="speedup", n_boot=2000)
        lo, hi = ci_b4["micro"]["ci95"]
        pt = ci_b4["micro"]["point"]
        assert lo <= pt <= hi
        assert lo > 1.05, f"{spec.name} failed Re-plan check vs B4a++: {ci_b4}"


@pytest.mark.skipif(not Q36_TRACE.exists() or not BENCH_JSON.exists(), reason="Real coupled Qwen3.6 trace missing")
def test_physical_pool_s1_slowdown_write_cap_and_power_identity() -> None:
    """Verify calibrated density profiles, power/energy identity, S1 streaming slowdown, and 204.8 GB/s write cap."""
    assert DENSITY_PROFILES["EvaCIM_SCR32_28nm"].cim_mm2_per_mib == pytest.approx(3.9349, rel=1e-4)
    assert DENSITY_PROFILES["ISSCC26_RawTile_28nm"].cim_mm2_per_mib == pytest.approx(21.8453, rel=1e-4)
    assert DENSITY_PROFILES["CoPackaged_7nm_Tier0"].cim_mm2_per_mib == pytest.approx(1.4200, rel=1e-4)

    df6 = audit_draft_safetensors("dflash_6l", QWEN36_35B_SPEC)
    df2 = audit_draft_safetensors("dflash2", QWEN3_30B_A3B_SPEC)
    assert df6.total_mib == pytest.approx(195.5576, abs=0.01)
    assert df2.total_mib == pytest.approx(135.7890, abs=0.01)

    area_p1 = compute_physical_area_and_static_power("EvaCIM_SCR32_28nm", pinned_weight_mib=18.0, has_gdn=True)
    assert 190.0 < area_p1["total_area_mm2"] < 210.0
    assert area_p1["pkg_static_power_w"] > area_p1["logic_static_power_w"] > 0.0
    area_b = compute_physical_area_and_static_power("EvaCIM_SCR32_28nm", pinned_weight_mib=0.0, probe_in_6t_sram=True, has_gdn=True)
    assert area_b["total_area_mm2"] < 120.0

    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    sim = V50UnifiedSimulator(arch=QWEN36_35B_SPEC, trace_path=Q36_TRACE, consolidated_benchmarks=bench, dataset_label="Q36")

    cfg_ar = V50SystemConfig(
        name="AR", draft_paradigm="none", max_draft_w=1, pinning_policy="none",
        bank_policy="modulo_default", use_dual_mode_gdn_sram=False, scheduler_policy="ar",
        tiers=TIERS_8WAY, weight_pool_mib=0.0,
    )
    cfg_s1 = V50SystemConfig(
        name="S1-12p5MB-64GBs-Serial", draft_paradigm="dflash_6l", max_draft_w=16,
        weight_pool_mib=12.5, allocation_policy="draft_first", draft_exec_mode="serial_stream_cim",
        stream_bw_gbps=64.0, bus_efficiency=0.85,
        bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2,
        scheduler_policy="ra_prism_lat", tiers=TIERS_8WAY, probe_quant_mode="w4a8",
        gdn_state_mode="rankk_fp8_24mb_async",
    )
    cfg_p1 = V50SystemConfig(
        name="P1-18MB-NMP", draft_paradigm="dflash_6l", max_draft_w=16,
        weight_pool_mib=18.0, bank_policy="po2_coact_graph_coloring",
        shadow_replication_ratio=0.25, spill_budget=2,
        scheduler_policy="ra_prism_lat", tiers=TIERS_8WAY, probe_quant_mode="w4a8",
        gdn_state_mode="rankk_fp8_24mb_async",
    )
    cfg_cap_256 = V50SystemConfig(
        name="DB-256", draft_paradigm="dflash_6l", max_draft_w=16,
        weight_pool_mib=18.0, allocation_policy="draft_first",
        draft_exec_mode="double_buffer_pipeline_cim",
        stream_bw_gbps=256.0, bus_efficiency=1.0, cim_write_bw_gbps=204.8,
        bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2,
        scheduler_policy="ra_prism_lat", tiers=TIERS_8WAY, probe_quant_mode="w4a8",
        gdn_state_mode="rankk_fp8_24mb_async",
    )
    cfg_cap_512 = V50SystemConfig(**{**cfg_cap_256.__dict__, "name": "DB-512", "stream_bw_gbps": 512.0})

    r_ar = sim.evaluate_v50(cfg_ar, accept_mode="qwen36_dflash_b16")
    r_s1 = sim.evaluate_v50(cfg_s1, accept_mode="qwen36_dflash_b16")
    r_p1 = sim.evaluate_v50(cfg_p1, accept_mode="qwen36_dflash_b16")
    r_256 = sim.evaluate_v50(cfg_cap_256, accept_mode="qwen36_dflash_b16")
    r_512 = sim.evaluate_v50(cfg_cap_512, accept_mode="qwen36_dflash_b16")

    for r in (r_ar, r_s1, r_p1):
        assert r.avg_power_w == pytest.approx(r.throughput_tok_s * r.energy_per_tok_mj / 1000.0, rel=1e-3)
        assert r.tok_per_j == pytest.approx(1000.0 / r.energy_per_tok_mj, rel=1e-3)
        assert r.avg_power_w > r.dynamic_avg_power_w

    assert r_s1.exposed_stream_wait_ms > 0.0
    assert r_s1.throughput_tok_s < r_ar.throughput_tok_s
    assert r_p1.exposed_stream_wait_ms == 0.0
    assert r_256.exposed_stream_wait_ms == pytest.approx(r_512.exposed_stream_wait_ms, rel=1e-6)
    assert r_256.throughput_tok_s == pytest.approx(r_512.throughput_tok_s, rel=1e-6)


@pytest.mark.skipif(not Q36_TRACE.exists() or not BENCH_JSON.exists(), reason="Real coupled Qwen3.6 trace missing")
def test_competitive_gdn_modes_slice_scaling_and_schedulers() -> None:
    """Verify SpecLA-fused, DeltaLog-async, 16/32/64-slice Rank-k scaling, HybridSpec-NMP, and Footprint-Only schedulers."""
    yp = json.loads(YOSYS_V50_JSON.read_text(encoding="utf-8"))

    # 1. Slice scaling doubles/quadruples pass latency cleanly while async overlap hides 32-slice commits
    l64, _, p64 = eval_v50_gdn_commit("rankk_fp8_24mb_sync", 30, 16, 5, yp, gdn_num_slices=64)
    l32, _, p32 = eval_v50_gdn_commit("rankk_fp8_24mb_sync", 30, 16, 5, yp, gdn_num_slices=32)
    l16, _, p16 = eval_v50_gdn_commit("rankk_fp8_24mb_sync", 30, 16, 5, yp, gdn_num_slices=16)
    assert p64 == p32 == p16 == 1
    assert l32 > 61440.0 and l16 > 122880.0 and l32 == pytest.approx(2.0 * l64, rel=0.01)

    # 2. DeltaLog-async hides stall behind draft overlap; SpecLA-fused exposes critical-path verify writeback
    l_dl_sync, _, _ = eval_v50_gdn_commit("deltalog_periodic_sync", 30, 16, 5, yp, draft_overlap_ns=0.0)
    l_dl_async, _, _ = eval_v50_gdn_commit("deltalog_async", 30, 16, 5, yp, draft_overlap_ns=80000.0)
    l_specla, _, _ = eval_v50_gdn_commit("specla_verify_fused", 30, 16, 5, yp, draft_overlap_ns=80000.0)
    assert l_dl_sync > 45000.0 and l_dl_async == 0.0
    assert 15000.0 < l_specla < 16000.0  # SpecLA cannot hide behind draft because it runs inside Verify(t+1)

    # 3. End-to-end simulator check on Qwen3.6: 32-slice area < 64-slice area; HybridSpec-NMP & Footprint-Only run cleanly
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    sim = V50UnifiedSimulator(arch=QWEN36_35B_SPEC, trace_path=Q36_TRACE, consolidated_benchmarks=bench, dataset_label="Q36")
    base_kw = dict(
        draft_paradigm="dflash_6l", max_draft_w=16, weight_pool_mib=18.0,
        bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2,
        tiers=TIERS_8WAY, probe_quant_mode="w4a8", gdn_state_mode="rankk_fp8_24mb_async",
    )
    r_64 = sim.evaluate_v50(V50SystemConfig(name="rk64", scheduler_policy="ra_prism_lat", gdn_num_slices=64, **base_kw))
    r_32 = sim.evaluate_v50(V50SystemConfig(name="rk32", scheduler_policy="ra_prism_lat", gdn_num_slices=32, **base_kw))
    r_sl = sim.evaluate_v50(V50SystemConfig(name="specla", scheduler_policy="ra_prism_lat", **{**base_kw, "gdn_state_mode": "specla_verify_fused"}))
    r_hs = sim.evaluate_v50(V50SystemConfig(name="hs", scheduler_policy="hybridspec_nmp", device_ctrl_latency_us=0.5, **{**base_kw, "use_4layer_probe": False, "probe_quant_mode": "none"}))
    r_fp = sim.evaluate_v50(V50SystemConfig(name="fp", scheduler_policy="footprint_only", **base_kw))

    assert r_32.area_mm2 < r_64.area_mm2
    assert r_sl.gdn_mean_exposed_us > r_64.gdn_mean_exposed_us
    assert r_64.throughput_tok_s > r_hs.throughput_tok_s > 1200.0
    assert r_fp.throughput_tok_s > 1200.0

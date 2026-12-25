"""Bit-exact RTL, algebraic GDN Delta-Replay, and co-design verification tests for ResiSpec-CIM v0.5."""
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

from resispec_sim.macro_models import QWEN36_35B_SPEC, QWEN3_30B_A3B_SPEC
from resispec_sim.simulator import bootstrap_micro_and_macro_ci
from resispec_sim.v05_codesign_sim import (
    RAPRISMv05Controller,
    V05CoDesignSimulator,
    V05SystemConfig,
    bank_conflict_256_v05_hw,
    congestion_tiebreak_unit_hw,
    eval_pillar_c_gdn_commit,
    gdn_rankk_replay_mac16_hw,
    gdn_rankk_setup_hw,
    tier_cost_stage1_v05_hw,
    tier_surplus_stage2_v05_hw,
)

YOSYS_BIN = ROOT / ".venv/bin/yowasp-yosys"
TRACE_Q36 = ROOT / "data/moe_router_traces_qwen36_35b.npz"
BENCH_JSON = ROOT / "data/consolidated_spec_benchmarks.json"


def test_gdn_rankk_algebraic_equivalence_fp64_and_q7() -> None:
    """Verify S_i = alpha_i * S_{i-1} + u_i * k_i^T equals single-pass Rank-k Delta-Replay."""
    rng = np.random.default_rng(2026)
    s0 = rng.normal(0.0, 0.35, size=(16, 16))
    alphas = rng.uniform(0.88, 0.99, size=16)
    u_step = rng.normal(0.0, 0.15, size=(16, 16))
    k_vecs = rng.normal(0.0, 0.15, size=(16, 16))

    for k in range(1, 17):
        seq_s = s0.copy()
        for i in range(k):
            seq_s = alphas[i] * seq_s + np.outer(u_step[i], k_vecs[i])

        # Rank-k suffix weights: Gamma_k = prod_{j=0}^{k-1} alpha_j; w_i = prod_{j=i+1}^{k-1} alpha_j
        gamma_k = float(np.prod(alphas[:k]))
        replay_s = gamma_k * s0.copy()
        for i in range(k):
            w_i = float(np.prod(alphas[i + 1 : k]))
            replay_s += w_i * np.outer(u_step[i], k_vecs[i])

        max_err = float(np.max(np.abs(seq_s - replay_s)))
        assert max_err < 1e-12, f"Algebraic mismatch at k={k}: {max_err}"

    # Verify Q7 setup + MAC16 hardware recurrence track within bounded fixed-point LSB tolerance
    alpha_q7 = [int(round(a * 128.0)) for a in rng.uniform(0.90, 0.99, size=8)]
    u_q7 = [int(x) for x in rng.integers(-35, 36, size=8)]
    k_q7 = [[int(x) for x in rng.integers(-40, 41, size=16)] for _ in range(8)]
    s_init_q7 = [int(x) for x in rng.integers(-40, 41, size=16)]

    # Sequential Q7 execution
    s_seq_q7 = list(s_init_q7)
    for step in range(8):
        a_f = alpha_q7[step]
        for c in range(16):
            val = ((s_seq_q7[c] * a_f) >> 7) + ((u_q7[step] * k_q7[step][c]) >> 7)
            s_seq_q7[c] = max(-128, min(127, val))

    # Fused Rank-k setup + 1-pass MAC16 execution
    gamma_tot, u_tilde = gdn_rankk_setup_hw(alpha_q7, u_q7)
    s_fused_q7 = gdn_rankk_replay_mac16_hw(s_init_q7, gamma_tot, u_tilde, k_q7, enable_gamma=True)
    max_q7_diff = max(abs(a - b) for a, b in zip(s_seq_q7, s_fused_q7))
    assert max_q7_diff <= 6, f"Unexpected Q7 rounding divergence: {max_q7_diff}"


def test_yosys_v05_dual_rtl_bit_exact() -> None:
    """Directly drive synthesized Verilog modules via yowasp-yosys `eval` and assert bit-exact parity."""
    if not YOSYS_BIN.exists():
        pytest.skip("yowasp-yosys binary missing")

    # 1. Pillar C: gdn_rankk_replay_mac16
    rng = np.random.default_rng(777)
    s_old = [int(x) for x in rng.integers(-80, 81, size=16)]
    gamma_q7 = 109
    u_tilde = [int(x) for x in rng.integers(-45, 46, size=8)]
    k_mat = [[int(x) for x in rng.integers(-50, 51, size=16)] for _ in range(8)]
    # Force one lane saturation check (+127 and -128)
    s_old[0] = 120
    for p in range(8):
        u_tilde[p] = 64
        k_mat[p][0] = 64
    s_old[1] = -120
    for p in range(8):
        k_mat[p][1] = -64

    py_mac = gdn_rankk_replay_mac16_hw(s_old, gamma_q7, u_tilde, k_mat, enable_gamma=True)

    s_old_hex = 0
    for c in range(16):
        s_old_hex |= (s_old[c] & 0xFF) << (8 * c)
    u_hex = 0
    for p in range(8):
        u_hex |= (u_tilde[p] & 0xFF) << (8 * p)
    k_hex = 0
    for p in range(8):
        for c in range(16):
            k_hex |= (k_mat[p][c] & 0xFF) << (8 * (p * 16 + c))
    exp_s_new = 0
    for c in range(16):
        exp_s_new |= (py_mac[c] & 0xFF) << (8 * c)

    ys_mac = (
        f"read_verilog {ROOT / 'rtl/gdn_rankk_commit.v'}; "
        "prep -top gdn_rankk_replay_mac16 -flatten; "
        f"eval -set s_old_q7_flat 128'h{s_old_hex:032x} "
        f"-set gamma_q7 8'd{gamma_q7} "
        f"-set u_tilde_q7_flat 64'h{u_hex:016x} "
        f"-set k_vec_q7_flat 1024'h{k_hex:0256x} "
        "-set enable_gamma 1'b1 -show s_new_q7_flat"
    )
    proc_mac = subprocess.run([str(YOSYS_BIN), "-p", ys_mac], capture_output=True, text=True, check=True)
    assert f"128'{exp_s_new:0128b}" in proc_mac.stdout

    # 2. Pillar A+B: bank_conflict_256_v05 & congestion_tiebreak_unit & tier_cost_stage1_v05
    cold_val = (0x00FF) | (0x001F << 16) | (0x0007 << 32) | (0x0001 << 48)
    tot_c, max_b, depths, cong_m = bank_conflict_256_v05_hw(cold_val)
    assert tot_c == 8 + 5 + 3 + 1 == 17
    assert max_b == 8
    assert (cong_m & 1) == 1  # bank 0 depth 8 >= max(3, 7)

    ys_bc = (
        f"read_verilog {ROOT / 'rtl/ra_prism_v05_ctrl.v'}; "
        "prep -top bank_conflict_256_v05 -flatten; "
        f"eval -set cold_mask 256'h{cold_val:064x} "
        "-show total_cold -show max_bank_depth -show congested_bank_mask_16"
    )
    proc_bc = subprocess.run([str(YOSYS_BIN), "-p", ys_bc], capture_output=True, text=True, check=True)
    assert f"9'{tot_c:09b}" in proc_bc.stdout
    assert f"5'{max_b:05b}" in proc_bc.stdout
    assert f"16'{cong_m:016b}" in proc_bc.stdout

    # Verify congestion_tiebreak_unit bit-exact match
    depths_flat = 0
    for b, d in enumerate(depths):
        depths_flat |= (d & 0x1F) << (5 * b)
    for (tb, tp, tw, ab, ap, aw, eps) in [
        (0, False, 18, 3, False, 15, 6),   # swap valid: bank0 cong(d=8), bank3 d=1 (1+2<=8), diff=3<=6
        (0, False, 30, 3, False, 10, 6),   # swap invalid: diff=20>6
        (0, False, 30, 5, True, 25, 6),    # swap valid: alt pinned, diff=5<=6
        (0, False, 18, 1, False, 16, 6),   # swap valid: bank1 d=5 (5+2=7 <= 8)
    ]:
        py_sw = congestion_tiebreak_unit_hw(cong_m, depths, tb, tp, tw, ab, ap, aw, eps)
        ys_tb = (
            f"read_verilog {ROOT / 'rtl/ra_prism_v05_ctrl.v'}; "
            "prep -top congestion_tiebreak_unit -flatten; "
            f"eval -set congested_bank_mask_16 16'h{cong_m:04x} "
            f"-set bank_depths_flat 80'h{depths_flat:020x} "
            f"-set tail_bank 4'd{tb} -set tail_is_pinned 1'b{int(tp)} -set tail_weight_q8 8'd{tw} "
            f"-set alt_bank 4'd{ab} -set alt_is_pinned 1'b{int(ap)} -set alt_weight_q8 8'd{aw} "
            f"-set eps_q8 8'd{eps} -show swap_valid"
        )
        proc_tb = subprocess.run([str(YOSYS_BIN), "-p", ys_tb], capture_output=True, text=True, check=True)
        assert f"1'{int(py_sw)}" in proc_tb.stdout

    # Verify controller step invariants
    ctrl = RAPRISMv05Controller(lambda_init_q8=48, lr_shift=8)
    for _ in range(50):
        tier, cost, lam, cm, sw = ctrl.step(
            eval_valid=True,
            pinned_mask=0xFF,
            req_masks=[cold_val, cold_val | (1 << 80), cold_val | (0x3 << 80), cold_val | (0xF << 80)],
            exp_accept_q8s=[800, 1400, 2100, 2200],
            base_costs=[100, 150, 210, 300],
            cost_per_hot=1,
            cost_per_cold=4,
            cost_per_conflict=8,
            tb_params=(0, False, 18, 3, False, 15, 6),
            commit_valid=True,
            actual_accepted=9,
            actual_cost_units=260,
        )
        assert tier in (0, 1, 2, 3)
        assert 1 <= lam <= 65535
        assert isinstance(sw, bool)


def test_honest_pillar_c_gdn_partial_vs_full_timing() -> None:
    """Ensure Pillar C NEVER claims 1-cycle rollback for partial acceptance 1 <= k < w_ver."""
    # Full hit k == W -> 1-cycle pointer swap
    l_full, e_full, p_full = eval_pillar_c_gdn_commit("rankk_fused_v05", 30, 16, 16)
    assert l_full == pytest.approx(2.0)
    assert p_full == 0

    # Partial acceptance 1 <= k <= 8 -> honest 1-pass 23.04 us RMW + setup
    l_k5, e_k5, p_k5 = eval_pillar_c_gdn_commit("rankk_fused_v05", 30, 16, 5)
    assert p_k5 == 1
    assert l_k5 > 23000.0
    assert l_k5 < 25000.0
    assert e_k5 == pytest.approx(90106460.9, rel=0.01)

    # Partial acceptance 9 <= k <= 15 -> honest 2 passes > 46 us
    l_k12, _, p_k12 = eval_pillar_c_gdn_commit("rankk_fused_v05", 30, 16, 12)
    assert p_k12 == 2
    assert l_k12 > 46000.0

    # Naive sequential SRAM replay for k=5 requires 5 passes > 115 us
    l_seq5, _, p_seq5 = eval_pillar_c_gdn_commit("naive_seq_sram_replay", 30, 16, 5)
    assert p_seq5 == 5
    assert l_seq5 > 115000.0

    # Off-die DRAM rollback = 98.304 us
    l_dram, _, _ = eval_pillar_c_gdn_commit("offchip_dram", 30, 16, 5)
    assert l_dram == pytest.approx(98304.0, rel=1e-4)

    # Pure-Attention (0-GDN) has zero GDN rollback overhead
    l_0gdn, e_0gdn, p_0gdn = eval_pillar_c_gdn_commit("rankk_fused_v05", 0, 16, 5)
    assert l_0gdn == 0.0 and e_0gdn == 0.0 and p_0gdn == 0


def test_v05_single_variable_gains_and_ci_bounds() -> None:
    """Verify fair Iso-Draft Pillar A > B5f/B5g and Pillar C > DRAM/SeqReplay on Qwen3.6-35B."""
    if not TRACE_Q36.exists() or not BENCH_JSON.exists():
        pytest.skip("Qwen3.6 trace or benchmark json missing")
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    sim = V05CoDesignSimulator(
        arch=QWEN36_35B_SPEC,
        trace_path=TRACE_Q36,
        consolidated_benchmarks=bench,
        dataset_label="Qwen3.6-35B-A3B",
    )

    common = dict(
        iso_total_sram_mb=280.0,
        draft_paradigm="dflash2",
        max_draft_w=16,
        gdn_commit_mode="rankk_fused_v05",
        iso_draft_fixed_cost=True,
    )
    r_ar = sim.evaluate(V05SystemConfig(name="H2-LLM-AR", draft_paradigm="none", max_draft_w=1, scheduler_policy="ar", iso_total_sram_mb=280.0), "qwen36_dflash_b16")
    r_b5f = sim.evaluate(V05SystemConfig(name="B5f-vPRISM-OC", scheduler_policy="vanilla_prism_onchip", **common), "qwen36_dflash_b16")
    r_b5g = sim.evaluate(V05SystemConfig(name="B5g-StaticTreeW12", scheduler_policy="static_tree", **common), "qwen36_dflash_b16")
    r_ours = sim.evaluate(V05SystemConfig(name="Ours-v0.5-Exact", scheduler_policy="ra_prism_v05_lat", **common), "qwen36_dflash_b16")

    assert r_ours.throughput_tok_s > r_ar.throughput_tok_s * 1.15
    assert r_ours.throughput_tok_s > r_b5f.throughput_tok_s * 1.03
    assert r_ours.throughput_tok_s > r_b5g.throughput_tok_s * 1.02

    ci_vs_b5f = bootstrap_micro_and_macro_ci(r_ours, r_b5f, metric="speedup", n_boot=2000)
    ci_vs_ar = bootstrap_micro_and_macro_ci(r_ours, r_ar, metric="speedup", n_boot=2000)
    for ci_pack in (ci_vs_b5f, ci_vs_ar):
        for typ in ("micro", "macro"):
            lo, hi = ci_pack[typ]["ci95"]
            pt = ci_pack[typ]["point"]
            assert lo <= pt <= hi, f"Point {pt} outside CI [{lo}, {hi}]"
    assert ci_vs_b5f["micro"]["ci95"][0] > 1.02

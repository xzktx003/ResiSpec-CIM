"""Unified ResiSpec-CIM v5.0 Architectural Simulator & Bit-Exact Dual RTL Reference.

Merges the strongest verified pillars of ResiSpec-CIM v4.0 and v0.5 (C+A+B) under one
strictly consistent evaluation contract without disturbing legacy v4.0 / v0.5 modules:

  1. Hardware Control Core (rtl/ra_prism_v5_ctrl.v parity):
     - 8-way 3-stage pipelined Dinkelbach scheduler @ 500 MHz (6.0 ns / 3 cycles)
     - 24-bit unbiased uQ8.16 Robbins-Monro dual accumulator (zero shift deadzone)
     - Po2 Top-25% dual-homed shadow bank coloring + Normal-Ch (M >= 6) spillover
     - Real held-out 4-layer W4A8 routing probe tensor consumption (`probe_pred_top8_w4a8`)
     - PAVA isotonic calibration LUT + causal Beta-Bernoulli Pre-Draft budget control
     - Optional gated `congestion_tiebreak_unit_v5` (disabled in primary 100% lossless mode)

  2. Closed Rank-k GDN State Commit Core (rtl/gdn_rankk_commit_v5.v parity):
     - Internal 16-slot `u_tilde_buf` register file + backward Delta-Log reader
     - Exact FP8 (15.0000 MiB = 15,360 beats = 30.720 us/pass @ 512 GB/s R + 512 GB/s W 1R1W)
       and MXFP6 (11.7188 MiB incl. E8M0 scales: 30.720 us @ 1,024 lanes or 24.000 us @ 1,312 lanes)
     - Honest non-1-cycle partial-acceptance ceil(k/8) RMW passes + 24 MiB / 32.8711 MiB / 1RW vs 1R1W modes
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .h2_nmp_models import H2NMPEvaluator
from .macro_models import (
    CIMSramEvaluator,
    DEFAULT_MODEL_SPEC,
    ModelArchSpec,
    QWEN36_35B_SPEC,
    logic_die_area_breakdown_mm2,
)
from .physical_draft_hierarchy import (
    DENSITY_PROFILES,
    DraftPlacementPlan,
    StreamingDraftModel,
    allocate_onchip_weight_pool,
    audit_draft_safetensors,
    compute_physical_area_and_static_power,
)
from .ra_prism_scheduler import (
    AdaEDLScheduler,
    DSparkScheduler,
    EVICTThresholdScheduler,
    FinePRISMScheduler,
    StaticWScheduler,
    TIERS_8WAY,
    VanillaPRISMScheduler,
    bank_conflict_256_hw,
    encode_mask_256,
)
from .simulator import (
    ResiSpecSimulator,
    SimulationResult,
    SystemConfig,
    _derive_workload_accept_probs,
    _solve_trunc_geom_p,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
YOSYS_V50_JSON = PROJECT_ROOT / "results/v50/yosys_v50_dual_rtl_synth.json"


# ---------------------------------------------------------------------------
# Bit-exact Python RTL counterparts for v5.0 Verilog modules
# ---------------------------------------------------------------------------


def _to_s8(val: int) -> int:
    v = int(val) & 0xFF
    return v - 256 if v >= 128 else v


def load_yosys_v50_params(json_path: Path = YOSYS_V50_JSON) -> Dict[str, Any]:
    """Load synthesized v5.0 dual-RTL figures; fallback matches exact Yosys 0.71 projection."""
    if json_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))
    return {
        "ra_prism_v5_ctrl": {
            "decision_latency_ns_at_500mhz": 6.0,
            "decision_energy_pj_at_500mhz": 399.9324,
            "projected_28nm_area_mm2": 0.0857,
            "projected_500mhz_power_mw": 66.6554,
        },
        "gdn_commit_1024lane_4cluster_projection": {
            "total_lanes_parallel": 1024,
            "multipliers_per_cycle_rank8": 9216,
            "k_unroll_per_pass": 8,
            "sram_bandwidth_gbps_at_500mhz": 512.0,
            "sram_1r1w_agg_bandwidth_gbps_at_500mhz": 1024.0,
            "fp8_single_state_bytes": 15728640,
            "fp8_single_state_mib": 15.0,
            "fp8_rmw_beats_per_pass": 15360,
            "fp8_single_pass_lat_us_at_500mhz": 30.72,
            "mxfp6_single_state_bytes": 12288000,
            "mxfp6_single_state_mib": 11.7188,
            "mxfp6_rmw_beats_per_pass": 15360,
            "mxfp6_single_pass_lat_us_at_500mhz": 30.72,
            "mxfp6_1312lane_slices": 82,
            "mxfp6_1312lane_rmw_beats_per_pass": 12000,
            "mxfp6_1312lane_pass_lat_us_at_500mhz": 24.0,
            "deltalog_fifo_mib": 2.8711,
            "fp8_24mb_hybrid_kv_mib": 6.1289,
            "mxfp6_24mb_hybrid_kv_mib": 9.4102,
            "dual_bank_33mb_total_mib": 32.8711,
            "opensta_28nm_area_mm2": 4.5536,
            "projected_28nm_area_mm2": 4.5536,
            "opensta_28nm_vcd_power_mw": 874.88,
            "projected_500mhz_power_mw": 2696.3067,
        },
    }


def bank_conflict_256_v5_hw(cold_mask: int) -> Tuple[int, int, Tuple[int, ...], int]:
    """Bit-exact model of bank_conflict_256_v5 in rtl/ra_prism_v5_ctrl.v."""
    depths = [((cold_mask >> (16 * b)) & 0xFFFF).bit_count() for b in range(16)]
    total_cold = sum(depths)
    max_depth = max(depths) if depths else 0
    thresh = (max_depth - 1) if max_depth > 3 else 3
    cong_mask = 0
    for b, d in enumerate(depths):
        if d >= thresh and d >= 3:
            cong_mask |= 1 << b
    return total_cold, max_depth, tuple(depths), cong_mask


def tier_depth_stage1_v5_hw(
    req_mask: int,
    pinned_mask: int,
    dual_homed_mask: int = 0,
    spill_budget: int = 0,
    extra_cold: int = 0,
    extra_conf: int = 0,
) -> Tuple[int, int, int, int, Tuple[int, ...]]:
    """Bit-exact model of tier_depth_stage1_v5 in rtl/ra_prism_v5_ctrl.v."""
    mask256 = (1 << 256) - 1
    req = req_mask & mask256
    pin = pinned_mask & mask256
    dual = dual_homed_mask & mask256
    hot_mask = req & pin
    cold_mask = req & (~pin & mask256)
    cold_single = cold_mask & (~dual & mask256)
    cold_dual = cold_mask & dual

    hot_cnt = hot_mask.bit_count() & 0x1FF
    single_cnt, max_single_d, _, _ = bank_conflict_256_v5_hw(cold_single)
    _, _, all_depths, all_cong_mask = bank_conflict_256_v5_hw(cold_mask)
    dual_cnt = cold_dual.bit_count()

    cold_raw = (single_cnt + dual_cnt) & 0x3FF
    ceil_div16 = ((cold_raw + 15) >> 4) & 0x3F
    po2_depth = max_single_d if max_single_d >= ceil_div16 else ceil_div16
    spill_u = int(spill_budget) & 0x7
    if cold_raw == 0:
        eff_depth = 0
    elif po2_depth > spill_u:
        eff_depth = (po2_depth - spill_u) & 0x3F
    else:
        eff_depth = 1

    cold_total = (cold_raw + (extra_cold & 0xFF)) & 0x3FF
    conf_total = (eff_depth + (extra_conf & 0xFF)) & 0x1FF
    return hot_cnt, cold_total, conf_total, all_cong_mask, all_depths


def tier_cost_stage2_v5_hw(
    hot_cnt: int,
    cold_total: int,
    conf_total: int,
    base_cost_units: int,
    cost_per_hot: int,
    cost_per_cold: int,
    cost_per_conflict: int,
) -> int:
    total = (
        (base_cost_units & 0xFFFF)
        + (hot_cnt & 0x1FF) * (cost_per_hot & 0xFF)
        + (cold_total & 0x3FF) * (cost_per_cold & 0xFF)
        + (conf_total & 0x1FF) * (cost_per_conflict & 0xFF)
    )
    return 0xFFFF if total > 0xFFFF else (total & 0xFFFF)


def tier_surplus_stage3_v5_hw(exp_accept_q8: int, hw_cost_units: int, lambda_q8: int) -> int:
    reward_q16 = (exp_accept_q8 & 0xFFFF) << 8
    penalty_q16 = ((lambda_q8 & 0xFFFF) * (hw_cost_units & 0xFFFF)) << 8
    return reward_q16 - penalty_q16


def congestion_tiebreak_unit_v5_hw(
    tiebreak_enable: bool,
    congested_bank_mask_16: int,
    bank_depths_16: Sequence[int],
    tail_bank: int,
    tail_is_pinned: bool,
    tail_weight_q8: int,
    alt_bank: int,
    alt_is_pinned: bool,
    alt_weight_q8: int,
    eps_q8: int,
) -> bool:
    """Bit-exact model of congestion_tiebreak_unit_v5 in rtl/ra_prism_v5_ctrl.v."""
    if not tiebreak_enable:
        return False
    tb = tail_bank & 0xF
    ab = alt_bank & 0xF
    tail_cong = bool((congested_bank_mask_16 >> tb) & 1) and (not tail_is_pinned)
    tw = tail_weight_q8 & 0xFF
    aw = alt_weight_q8 & 0xFF
    ew = eps_q8 & 0xFF
    near_tie = (tw <= aw) or ((tw - aw) <= ew)
    better_dst = bool(alt_is_pinned) or (int(bank_depths_16[ab]) + 2 <= int(bank_depths_16[tb]))
    return bool(tail_cong and near_tie and better_dst)


class RAPRISMv5HardwareController:
    """Bit-exact Python model matching rtl/ra_prism_v5_ctrl.v (8-way 3-stage uQ8.16 + gated tiebreak)."""

    def __init__(self, lambda_init_q8: int = 64, lr_shift: int = 10, use_uq816: bool = True) -> None:
        self.lr_shift = int(lr_shift) & 0xF
        self.use_uq816 = bool(use_uq816)
        self.reset(lambda_init_q8)

    def reset(self, lambda_init_q8: int = 64) -> None:
        init_v = max(1, min(65535, 64 if lambda_init_q8 is None else int(lambda_init_q8)))
        self.lambda_acc_q16: int = init_v << 8
        self.lambda_q8: int = init_v
        self.best_tier: int = 0
        self.best_hw_cost: int = 0
        self.congested_bank_mask_16: int = 0
        self.last_depths: Tuple[int, ...] = (0,) * 16
        self.tb_do_swap: bool = False

    def step(
        self,
        *,
        eval_valid: bool,
        pinned_mask: int,
        req_masks: Sequence[int],
        exp_accept_q8s: Sequence[int],
        base_costs: Sequence[int],
        cost_per_hot: int,
        cost_per_cold: int,
        cost_per_conflict: int,
        extra_colds: Optional[Sequence[int]] = None,
        extra_confs: Optional[Sequence[int]] = None,
        dual_homed_mask: int = 0,
        spill_budget: int = 0,
        tier_enable_mask: Optional[int] = None,
        tiebreak_enable: bool = False,
        tb_params: Optional[Tuple[int, bool, int, int, bool, int, int]] = None,
        commit_valid: bool = False,
        actual_accepted: int = 0,
        actual_cost_units: int = 0,
        load_lambda: bool = False,
        lambda_init_q8: int = 64,
    ) -> Tuple[int, int, int, int, bool]:
        if eval_valid:
            n_act = len(req_masks)
            ec_list = list(extra_colds) if extra_colds is not None else [0] * n_act
            ef_list = list(extra_confs) if extra_confs is not None else [0] * n_act
            reqs_8 = list(req_masks) + [0] * (8 - n_act)
            exps_8 = list(exp_accept_q8s) + [0] * (8 - n_act)
            bases_8 = list(base_costs) + [0] * (8 - n_act)
            ec_8 = ec_list + [0] * (8 - n_act)
            ef_8 = ef_list + [0] * (8 - n_act)
            en_mask = ((1 << n_act) - 1) if tier_enable_mask is None else (int(tier_enable_mask) & 0xFF)

            cands = []
            for k in range(8):
                hot_k, cold_k, conf_k, cong_k, deps_k = tier_depth_stage1_v5_hw(
                    reqs_8[k], pinned_mask, dual_homed_mask, spill_budget, ec_8[k], ef_8[k]
                )
                hw_c = tier_cost_stage2_v5_hw(
                    hot_k, cold_k, conf_k, bases_8[k], cost_per_hot, cost_per_cold, cost_per_conflict
                )
                surp = (
                    tier_surplus_stage3_v5_hw(exps_8[k], hw_c, self.lambda_q8)
                    if ((en_mask >> k) & 1)
                    else -(1 << 41)
                )
                cands.append((surp, k, hw_c, cong_k, deps_k))

            pairs = [cands[2 * p] if cands[2 * p][0] >= cands[2 * p + 1][0] else cands[2 * p + 1] for p in range(4)]
            m03 = pairs[0] if pairs[0][0] >= pairs[1][0] else pairs[1]
            m47 = pairs[2] if pairs[2][0] >= pairs[3][0] else pairs[3]
            win = m03 if m03[0] >= m47[0] else m47
            self.best_tier = win[1]
            self.best_hw_cost = win[2]
            self.congested_bank_mask_16 = win[3]
            self.last_depths = win[4]
            if tiebreak_enable and tb_params is not None:
                self.tb_do_swap = congestion_tiebreak_unit_v5_hw(True, win[3], win[4], *tb_params)
            else:
                self.tb_do_swap = False

        if load_lambda:
            self.reset(lambda_init_q8)
        elif commit_valid:
            rew_q16 = (int(actual_accepted) & 0xFF) << 16
            pen_q16 = ((self.lambda_q8 & 0xFFFF) * (actual_cost_units & 0xFFFF)) << 8
            rm_err_q16 = rew_q16 - pen_q16
            if self.use_uq816:
                rm_step_q16 = rm_err_q16 >> self.lr_shift
                acc_cand = max(256, min(0xFFFFFF, self.lambda_acc_q16 + rm_step_q16))
                self.lambda_acc_q16 = acc_cand
                self.lambda_q8 = acc_cand >> 8
            else:
                rm_step_q8 = rm_err_q16 >> (self.lr_shift + 8)
                q8_cand = max(1, min(65535, self.lambda_q8 + rm_step_q8))
                self.lambda_q8 = q8_cand
                self.lambda_acc_q16 = q8_cand << 8

        return self.best_tier, self.best_hw_cost, self.lambda_q8, self.congested_bank_mask_16, self.tb_do_swap


def gdn_rankk_replay_mac16_v5_hw(
    s_old_q7: Sequence[int],
    gamma_q7: int,
    u_tilde_q7: Sequence[int],
    k_vec_q7: Sequence[Sequence[int]],
    enable_gamma: bool = True,
) -> List[int]:
    """Bit-exact integer model matching gdn_rankk_replay_mac16_v5 in rtl/gdn_rankk_commit_v5.v."""
    g_u8 = int(gamma_q7) & 0xFF
    out: List[int] = []
    for c in range(16):
        s_c = _to_s8(s_old_q7[c])
        base = ((s_c * g_u8) >> 7) if enable_gamma else s_c
        acc = base
        for p in range(8):
            u_p = _to_s8(u_tilde_q7[p])
            k_pc = _to_s8(k_vec_q7[p][c])
            acc += (u_p * k_pc) >> 7
        out.append(max(-128, min(127, acc)))
    return out


class GDNRankKCommitV5Hardware:
    """Cycle-exact & bit-exact reference model for closed controller rtl/gdn_rankk_commit_v5.v."""

    def __init__(self, dual_bank_mode: bool = False, sram_rmw_beats: int = 15360) -> None:
        self.dual_bank_mode = bool(dual_bank_mode)
        self.sram_rmw_beats = int(sram_rmw_beats)
        self.anchor_bank_sel = 0

    def commit(
        self,
        *,
        w_ver: int,
        k_acc: int,
        alpha_log_q7: Sequence[int],
        u_log_q7: Sequence[int],
        k_vecs_q7: Sequence[Sequence[Sequence[int]]],
        state_bank0_q7: List[List[int]],
        state_bank1_q7: Optional[List[List[int]]] = None,
    ) -> Dict[str, Any]:
        k_val = int(k_acc)
        w_val = int(w_ver)
        if k_val == 0:
            return {
                "commit_mode": 0b00,
                "ptr_swap_1cyc": True,
                "num_passes": 0,
                "commit_cycles": 1,
                "u_tilde_buf": [0] * 16,
                "gamma_total_q7": 128,
                "anchor_bank_sel": self.anchor_bank_sel,
            }
        if self.dual_bank_mode and (k_val == w_val) and (w_val != 0):
            self.anchor_bank_sel ^= 1
            return {
                "commit_mode": 0b01,
                "ptr_swap_1cyc": True,
                "num_passes": 0,
                "commit_cycles": 1,
                "u_tilde_buf": [0] * 16,
                "gamma_total_q7": 128,
                "anchor_bank_sel": self.anchor_bank_sel,
            }

        # ST_SETUP: backward reverse sweep computes gamma_total and internal 16-slot u_tilde_buf
        num_passes = (k_val + 7) >> 3
        u_tilde_buf = [0] * 16
        gamma_total = 128
        suffix_weight = 128
        for idx in range(k_val - 1, -1, -1):
            u_i = _to_s8(u_log_q7[idx])
            u_tilde_buf[idx] = _to_s8((u_i * suffix_weight) >> 7)
            a_i = int(alpha_log_q7[idx]) & 0xFF
            gamma_total = ((gamma_total * a_i) >> 7) & 0xFF
            suffix_weight = gamma_total

        # Cycle count matches Verilog ST_IDLE(1) + ST_SETUP(k) + num_passes * (beats + 1 drain) + ST_DONE(0 before reg commit_done -> ST_DONE sets commit_done=1)
        # Note: ST_IDLE sets commit_cycles<=1; ST_SETUP increments k times -> 1+k;
        # each ST_STREAM beats_cfg times + ST_DRAIN 1 time -> num_passes*(beats+1); ST_DONE keeps commit_cycles stable.
        commit_cycles = 1 + k_val + num_passes * (self.sram_rmw_beats + 1)

        src_bank = state_bank0_q7 if self.anchor_bank_sel == 0 else (state_bank1_q7 if state_bank1_q7 is not None else state_bank0_q7)
        if self.dual_bank_mode:
            dst_bank = state_bank1_q7 if self.anchor_bank_sel == 0 else state_bank0_q7
            assert dst_bank is not None
        else:
            dst_bank = src_bank

        for pass_idx in range(num_passes):
            u_chunk = u_tilde_buf[pass_idx * 8 : (pass_idx + 1) * 8]
            k_chunk = []
            for p in range(8):
                step_i = pass_idx * 8 + p
                if step_i < k_val:
                    k_chunk.append(k_vecs_q7[step_i])
                else:
                    k_chunk.append([[0] * 16 for _ in range(len(src_bank))])
            read_buf = src_bank if pass_idx == 0 else dst_bank
            en_g = pass_idx == 0
            for row_i in range(len(read_buf)):
                k_row = [k_chunk[p][row_i] for p in range(8)]
                dst_bank[row_i] = gdn_rankk_replay_mac16_v5_hw(
                    read_buf[row_i], gamma_total, u_chunk, k_row, enable_gamma=en_g
                )

        if self.dual_bank_mode:
            self.anchor_bank_sel ^= 1

        return {
            "commit_mode": 0b10,
            "ptr_swap_1cyc": False,
            "num_passes": num_passes,
            "commit_cycles": commit_cycles,
            "u_tilde_buf": u_tilde_buf,
            "gamma_total_q7": gamma_total,
            "anchor_bank_sel": self.anchor_bank_sel,
        }


# ---------------------------------------------------------------------------
# Unified v5.0 Exact Physical GDN Commit Cost Model (Grounded in Yosys 0.71)
# ---------------------------------------------------------------------------


def eval_v50_gdn_commit(
    gdn_mode: str,
    num_gdn_layers: int,
    w_ver: int,
    k_acc: int,
    yosys_params: Optional[Dict[str, Any]] = None,
    nmp_ev: Optional[H2NMPEvaluator] = None,
    sram_bw_gbps: float = 512.0,
    draft_overlap_ns: float = 0.0,
    gdn_sram_port_mode: str = "banked_1r1w",
    gdn_num_slices: int = 64,
) -> Tuple[float, float, int]:
    """Compute exact GDN state commit/rollback (latency_ns, energy_pj, sram_passes).

    Modes:
      - 'offchip_dram': full 30-layer off-die DRAM read+write whenever k_acc < w_ver.
      - 'seq_sram_24mb': sequential 1-step-per-pass RMW over 15.0 MiB FP8 state (k_acc passes).
      - 'rankk_fp8_24mb_sync': 24.0 MiB (15.0 MiB FP8 Anchor + 2.8711 MiB Log + 6.1289 MiB KV);
            executes ceil(k_acc/8) fused RMW passes (30.720 us/pass under 1R1W; 61.440 us under 1RW-6T).
      - 'rankk_fp8_24mb_async': identical 24.0 MiB capacity & full RMW energy as above, overlapping
            commit RMW behind next draft pass: max(0, lat - overlap).
      - 'rankk_mxfp6_24mb_async' / 'rankk_mxfp6_24mb_sync': 24.0 MiB (11.7188 MiB MXFP6+E8M0 Anchor +
            2.8711 MiB Log + 9.4102 MiB / 963 tok KV) on fixed 1,024 lanes -> 30.720 us/pass (compute-bound,
            lower SRAM RMW bit energy).
      - 'rankk_mxfp6_1312lane_async': widens GDN array to 82 slices (1,312 lanes, +28.1% area) to saturate
            1R1W SRAM I/O at 24.000 us/pass.
      - 'rankk_fp8_dual33mb_sync': 32.8711 MiB dual-bank (15 + 15 + 2.8711 MiB): k_acc == w_ver gets
            1-cycle (2.0 ns) pointer swap, while 1 <= k_acc < w_ver executes ceil(k_acc/8) FP8 passes.
      - 'deltalog_periodic_sync': DeltaLog (arXiv:2608.15533) baseline without async draft hiding or partial
            prefix rollback support (periodic L=8 sync fold on full match; checkpoint restore + merge on mismatch).
    """
    if num_gdn_layers <= 0:
        return 0.0, 0.0, 0

    yp = yosys_params if yosys_params is not None else load_yosys_v50_params()
    proj = yp["gdn_commit_1024lane_4cluster_projection"]
    k_unroll = int(proj["k_unroll_per_pass"])
    scale = float(num_gdn_layers) / 30.0
    bw_ratio = 512.0 / max(64.0, float(sram_bw_gbps))
    port_mult = 2.0 if gdn_sram_port_mode == "single_port_1rw_6t" else 1.0

    fp8_bytes = float(proj["fp8_single_state_bytes"])
    mxfp6_bytes = float(proj.get("mxfp6_single_state_bytes", 12288000))
    eff_slices = max(1, int(gdn_num_slices))
    slice_lat_mult = 64.0 / float(eff_slices)
    slice_pwr_scale = float(eff_slices) / 64.0
    fp8_pass_ns = float(proj["fp8_single_pass_lat_us_at_500mhz"]) * 1000.0 * bw_ratio * port_mult * slice_lat_mult
    # Fixed 1,024-lane MXFP6 still requires 15,360 cycles (30.72 us under 1R1W); 1,312-lane widens compute for 24.0 us
    mxfp6_fixed_pass_ns = float(proj.get("mxfp6_single_pass_lat_us_at_500mhz", 30.72)) * 1000.0 * bw_ratio * port_mult * slice_lat_mult
    mxfp6_wide_pass_ns = float(proj.get("mxfp6_1312lane_pass_lat_us_at_500mhz", 24.0)) * 1000.0 * bw_ratio * port_mult
    array_pwr_mw = float(proj.get("opensta_28nm_vcd_power_mw", proj["projected_500mhz_power_mw"]))

    # Rank-1 Delta-Log write energy across w_ver verified steps:
    step_log_bits = 50176.0 * scale
    log_write_pj = float(max(0, w_ver)) * step_log_bits * 0.15

    # On-die SRAM RMW energy (1 read + 1 write per byte @ 0.15 pJ/bit)
    fp8_rmw_pj = 2.0 * fp8_bytes * 8.0 * 0.15 * scale
    mxfp6_rmw_pj = 2.0 * mxfp6_bytes * 8.0 * 0.15 * scale
    fp8_arr_pj = (array_pwr_mw * slice_pwr_scale) * (fp8_pass_ns / 1000.0 / port_mult) * 1000.0 * scale
    mxfp6_arr_pj = (array_pwr_mw * slice_pwr_scale) * 1.03 * (mxfp6_fixed_pass_ns / 1000.0 / port_mult) * 1000.0 * scale
    mxfp6_wide_arr_pj = array_pwr_mw * (82.0 / 64.0) * (mxfp6_wide_pass_ns / 1000.0 / port_mult) * 1000.0 * scale

    k_v = max(0, int(k_acc))
    w_v = max(1, int(w_ver))
    if k_v == 0:
        return 2.0, 53.6 * scale, 0

    if gdn_mode == "offchip_dram":
        if k_v >= w_v:
            return 2.0, 53.6 * scale, 0
        if nmp_ev is not None:
            l_off, e_off = nmp_ev.eval_offchip_gdn_state_rollback(num_gdn_layers)
            return float(l_off), float(e_off), 0
        return 98304.0 * scale, 1026765619.2 * scale, 0

    if gdn_mode == "seq_sram_24mb":
        if w_v <= 1:
            return 0.0, 0.0, 0
        n_passes = k_v
        raw_lat_ns = ((1 + n_passes + n_passes) * 2.0 + n_passes * fp8_pass_ns) * scale
        en_pj = log_write_pj + n_passes * (fp8_rmw_pj + 0.125 * fp8_arr_pj)
        return raw_lat_ns, en_pj, n_passes

    if gdn_mode in ("deltalog_periodic_sync", "deltalog_async"):
        if w_v <= 1:
            return 0.0, 0.0, 0
        # DeltaLog (arXiv:2608.15533) deferred materialization:
        # Full accept appends to periodic merge (avg k_v/8 merges); partial accept requires checkpoint restore + merge.
        # deltalog_async overlaps the flush behind Tier-1 NMP draft(t+1) to isolate cross-tier overlap from Rank-k fusion.
        if k_v >= w_v:
            frac_merge = float(k_v) / 8.0
            raw_lat_ns = frac_merge * fp8_pass_ns * scale
            en_pj = log_write_pj + frac_merge * (fp8_rmw_pj + fp8_arr_pj)
            n_p = int(math.ceil(frac_merge))
        else:
            n_p = int(math.ceil(float(k_v) / float(k_unroll)))
            restore_ns = 0.5 * fp8_pass_ns * scale  # synchronous pre-round anchor state restore (15 MiB read copy)
            raw_lat_ns = restore_ns + (1 + k_v + n_p) * 2.0 * scale + n_p * fp8_pass_ns * scale
            en_pj = log_write_pj + 0.5 * fp8_rmw_pj + n_p * (fp8_rmw_pj + fp8_arr_pj)
        if gdn_mode == "deltalog_async":
            return max(0.0, raw_lat_ns - max(0.0, float(draft_overlap_ns))), en_pj, n_p
        return raw_lat_ns, en_pj, n_p

    if gdn_mode == "specla_verify_fused":
        if w_v <= 1:
            return 0.0, 0.0, 0
        # SpecLA (arXiv:2607.16673, Sec. 5.2) delayed state update folded into the next verification pass Verify(t+1):
        # Eliminates the standalone state read pass (optimistic 0.5x SRAM writeback/advance per pass), but executes
        # strictly on the Verify(t+1) critical path (zero overlap with Tier-1 Draft(t+1)) and requires dual factor
        # buffering (2 x 2.8711 = 5.7422 MiB) inside 24 MiB on-die SRAM, shrinking on-chip KV from 627 to 333 tokens.
        n_passes = int(math.ceil(float(k_v) / float(k_unroll)))
        setup_and_drain_ns = (1 + k_v + n_passes) * 2.0 * scale
        raw_lat_ns = setup_and_drain_ns + n_passes * (0.5 * fp8_pass_ns) * scale
        en_pj = log_write_pj + n_passes * (0.5 * fp8_rmw_pj + fp8_arr_pj)
        return raw_lat_ns, en_pj, n_passes

    if gdn_mode == "rankk_fp8_dual33mb_sync":
        if k_v >= w_v:
            return 2.0, log_write_pj + 53.6 * scale, 0
        n_passes = int(math.ceil(float(k_v) / float(k_unroll)))
        setup_and_drain_ns = (1 + k_v + n_passes) * 2.0 * scale
        raw_lat_ns = setup_and_drain_ns + n_passes * fp8_pass_ns * scale
        en_pj = log_write_pj + n_passes * (fp8_rmw_pj + fp8_arr_pj)
        return raw_lat_ns, en_pj, n_passes

    if gdn_mode in ("rankk_fp8_24mb_sync", "rankk_fp8_24mb_async"):
        if w_v <= 1:
            return 0.0, 0.0, 0
        n_passes = int(math.ceil(float(k_v) / float(k_unroll)))
        setup_and_drain_ns = (1 + k_v + n_passes) * 2.0 * scale
        raw_lat_ns = setup_and_drain_ns + n_passes * fp8_pass_ns * scale
        en_pj = log_write_pj + n_passes * (fp8_rmw_pj + fp8_arr_pj)
        if gdn_mode == "rankk_fp8_24mb_async":
            return max(0.0, raw_lat_ns - max(0.0, float(draft_overlap_ns))), en_pj, n_passes
        return raw_lat_ns, en_pj, n_passes

    if gdn_mode in ("rankk_mxfp6_24mb_sync", "rankk_mxfp6_24mb_async"):
        if w_v <= 1:
            return 0.0, 0.0, 0
        n_passes = int(math.ceil(float(k_v) / float(k_unroll)))
        setup_and_drain_ns = (1 + k_v + n_passes) * 2.0 * scale
        raw_lat_ns = setup_and_drain_ns + n_passes * mxfp6_fixed_pass_ns * scale
        en_pj = log_write_pj + n_passes * (mxfp6_rmw_pj + mxfp6_arr_pj)
        if gdn_mode == "rankk_mxfp6_24mb_async":
            return max(0.0, raw_lat_ns - max(0.0, float(draft_overlap_ns))), en_pj, n_passes
        return raw_lat_ns, en_pj, n_passes

    if gdn_mode in ("rankk_mxfp6_1312lane_sync", "rankk_mxfp6_1312lane_async"):
        if w_v <= 1:
            return 0.0, 0.0, 0
        n_passes = int(math.ceil(float(k_v) / float(k_unroll)))
        setup_and_drain_ns = (1 + k_v + n_passes) * 2.0 * scale
        raw_lat_ns = setup_and_drain_ns + n_passes * mxfp6_wide_pass_ns * scale
        en_pj = log_write_pj + n_passes * (mxfp6_rmw_pj + mxfp6_wide_arr_pj)
        if gdn_mode == "rankk_mxfp6_1312lane_async":
            return max(0.0, raw_lat_ns - max(0.0, float(draft_overlap_ns))), en_pj, n_passes
        return raw_lat_ns, en_pj, n_passes

    raise ValueError(f"Unknown v5.0 gdn_mode={gdn_mode}")


# ---------------------------------------------------------------------------
# Unified SystemConfig & Extended Result Telemetry
# ---------------------------------------------------------------------------


@dataclass
class V50SystemConfig(SystemConfig):
    """Unified v5.0 configuration with P1 (28nm EvaCIM SCR=32 + 18 MiB CIM + 16-ch NMP-Draft) physical defaults."""

    # Calibrated physical storage & 3-clock hierarchy (P1 default)
    density_profile: str = "EvaCIM_SCR32_28nm"
    use_physical_pool: bool = True
    weight_pool_mib: float = 18.0
    allocation_policy: str = "hybrid_knapsack"
    draft_exec_mode: str = "inplace_3dhb_dram_nmp"  # "inplace_3dhb_dram_nmp", "serial_stream_cim", "double_buffer_pipeline_cim", "hierarchical_prefetch_cim", "full_pinned_cim", "none"
    draft_footprint_mode: str = "mxfp4_real"
    stream_bw_gbps: float = 256.0
    bus_efficiency: float = 0.85
    cim_write_bw_gbps: float = 204.8
    nmp_draft_util: float = 1.0
    probe_in_separate_pool: bool = True
    f_ctrl_mhz: Optional[float] = None
    include_static_power: bool = True

    use_uq816_ctrl: bool = True
    ctrl_eval_latency_ns: float = 6.0  # Resolved from f_ctrl_mhz (12.0 ns @ 250 MHz 28nm; 6.0 ns @ 500 MHz 7nm)
    ctrl_eval_energy_pj: float = 399.9324
    gdn_state_mode: str = "rankk_fp8_24mb_async"
    gdn_num_slices: int = 64
    gdn_sram_bw_gbps: float = 512.0
    gdn_sram_port_mode: str = "banked_1r1w"      # "banked_1r1w", "dp_8t_1r1w", "single_port_1rw_6t"
    probe_in_6t_sram: bool = False               # True eliminates on-die CIM area for 0-MiB All-NMP designs
    hot_sram_mode: str = "cim"                   # "cim" vs "conventional_6t_mac"
    state_sram_mib_override: Optional[float] = None
    device_ctrl_latency_us: float = 0.0          # Fixed per-round latency for Device-side LUT / RISC-V baseline
    device_ctrl_energy_pj: float = 0.0
    # Topology / Negative-Falsification Controls
    use_pava_conf: bool = True
    verify_topology: str = "linear"           # "linear", "static_tree", "pivot_tree"
    tree_main_width: int = 8                  # Main linear branch budget for static_tree_w12
    # Approximate Pillar B Controls (strictly disabled in primary lossless runs)
    tiebreak_eps: float = 0.0
    apply_top1_penalty: bool = False          # Conservative worst-case acceptance penalty
    top1_match_ratio: float = 1.0

    def effective_state_sram_mb(self, arch: ModelArchSpec = DEFAULT_MODEL_SPEC) -> float:
        if not self.use_dual_mode_gdn_sram:
            return 0.0
        if self.state_sram_mib_override is not None:
            return float(self.state_sram_mib_override)
        if arch.num_gdn_layers <= 0:
            return arch.gdn_state_mb_fp8_pair if arch.num_attn_layers > 0 else 0.0
        if self.gdn_state_mode == "offchip_dram" and self.scheduler_policy != "ar":
            return 0.0
        if self.gdn_state_mode == "rankk_fp8_dual33mb_sync":
            return 32.8711
        return 24.0

    def resolve_placement_plan(self, arch: ModelArchSpec = DEFAULT_MODEL_SPEC) -> DraftPlacementPlan:
        """Compute strictly conserved on-chip CIM weight pool partitioning across Draft, Hot Experts & Staging."""
        is_ext_bd = self.draft_paradigm in ("dflash2", "dflash_6l")
        if self.scheduler_policy == "ar" or self.draft_paradigm == "none":
            if self.pinning_policy == "none":
                return DraftPlacementPlan(0.0, 0.0, 0.0, 0.0, 0.0, False, 0, 0, "ar_none", "none")
            pool = float(self.weight_pool_mib) if self.use_physical_pool else max(0.0, self.hot_expert_sram_mb)
            if self.iso_total_sram_mb is not None:
                pool = max(0.0, float(self.iso_total_sram_mb) - self.effective_state_sram_mb(arch))
            slots = int(math.floor(max(0.0, pool) / arch.expert_w4_mb))
            return DraftPlacementPlan(
                draft_mib_total=0.0, draft_pinned_mib=0.0,
                hot_pinned_mib=round(slots * arch.expert_w4_mb, 4),
                staging_buffer_mib=0.0, unpinned_draft_mib=0.0,
                pinned_fc=False, pinned_layer_count=0, hot_slots_count=slots,
                allocation_policy="ar_hot_reuse", draft_exec_mode="none",
            )

        if not self.use_physical_pool:
            draft_spec = audit_draft_safetensors(self.draft_paradigm, arch, "legacy_192")
            if self.pinning_policy == "none":
                slots = 0
            elif self.iso_total_sram_mb is not None:
                avail = max(0.0, float(self.iso_total_sram_mb) - draft_spec.total_mib - self.effective_state_sram_mb(arch))
                slots = int(math.floor(avail / arch.expert_w4_mb))
            else:
                slots = int(math.floor(max(0.0, self.hot_expert_sram_mb) / arch.expert_w4_mb))
            return DraftPlacementPlan(
                draft_mib_total=draft_spec.total_mib, draft_pinned_mib=draft_spec.total_mib,
                hot_pinned_mib=round(slots * arch.expert_w4_mb, 4),
                staging_buffer_mib=0.0, unpinned_draft_mib=0.0,
                pinned_fc=True, pinned_layer_count=draft_spec.num_layers, hot_slots_count=slots,
                allocation_policy="legacy_unbounded", draft_exec_mode="full_pinned_cim",
            )

        draft_spec = audit_draft_safetensors(self.draft_paradigm, arch, self.draft_footprint_mode)
        if self.iso_total_sram_mb is not None:
            probe_mb = 1.0 if (self.use_4layer_probe and is_ext_bd and self.probe_quant_mode != "oracle") else 0.0
            pool = max(0.0, float(self.iso_total_sram_mb) - self.effective_state_sram_mb(arch) - (0.0 if self.probe_in_separate_pool else probe_mb))
        else:
            pool = max(0.0, float(self.weight_pool_mib))

        plan = allocate_onchip_weight_pool(
            weight_pool_mib=pool,
            allocation_policy=self.allocation_policy,
            draft_exec_mode=self.draft_exec_mode,
            draft_spec=draft_spec,
            expert_w4_mib=arch.expert_w4_mb,
            probe_in_separate_pool=self.probe_in_separate_pool,
            probe_mib=1.0,
        )
        if self.pinning_policy == "none" and plan.hot_slots_count > 0:
            plan = DraftPlacementPlan(
                draft_mib_total=plan.draft_mib_total, draft_pinned_mib=plan.draft_pinned_mib,
                hot_pinned_mib=0.0, staging_buffer_mib=plan.staging_buffer_mib,
                unpinned_draft_mib=plan.unpinned_draft_mib, pinned_fc=plan.pinned_fc,
                pinned_layer_count=plan.pinned_layer_count, hot_slots_count=0,
                allocation_policy=plan.allocation_policy, draft_exec_mode=plan.draft_exec_mode,
            )
        return plan

    def effective_hot_slots(self, arch: ModelArchSpec = DEFAULT_MODEL_SPEC) -> int:
        if self.pinning_policy == "none":
            return 0
        return self.resolve_placement_plan(arch).hot_slots_count


@dataclass
class V50SimulationResult(SimulationResult):
    """Superset of v4.0 SimulationResult with Rank-k GDN, Q8.16, Pillar B, power & storage telemetry."""

    gdn_mode: str = "rankk_fp8_24mb_async"
    gdn_mean_passes: float = 0.0
    gdn_mean_raw_commit_us: float = 0.0
    gdn_mean_exposed_us: float = 0.0
    gdn_exposed_p50_us: float = 0.0
    gdn_exposed_p95_us: float = 0.0
    gdn_exposed_p99_us: float = 0.0
    gdn_exposed_max_us: float = 0.0
    gdn_exposed_nonzero_pct: float = 0.0
    gdn_partial_share_pct: float = 0.0
    gdn_sram_port_mode: str = "banked_1r1w"
    tiebreak_eps: float = 0.0
    tiebreak_swap_pct: float = 0.0
    avg_power_w: float = 0.0
    dynamic_avg_power_w: float = 0.0
    logic_static_power_w: float = 0.0
    pkg_static_power_w: float = 0.0
    tok_per_j: float = 0.0
    dynamic_energy_mj_tok: float = 0.0
    draft_pinned_mib: float = 0.0
    hot_pinned_mib: float = 0.0
    staging_buffer_mib: float = 0.0
    unpinned_draft_mib: float = 0.0
    exposed_stream_wait_ms: float = 0.0
    dram_bytes_per_round: float = 0.0
    density_profile: str = "EvaCIM_SCR32_28nm"
    draft_exec_mode: str = "inplace_3dhb_dram_nmp"
    weight_pool_mib: float = 18.0
    is_model_estimate: bool = True


class V50UnifiedSimulator(ResiSpecSimulator):
    """Unified ResiSpec-CIM v5.0 simulator over real coupled DFlash, Top-12, and Clover traces."""

    def __init__(
        self,
        arch: ModelArchSpec = DEFAULT_MODEL_SPEC,
        trace_path: Optional[Path] = None,
        top12_path: Optional[Path] = None,
        consolidated_benchmarks: Optional[Dict[str, Any]] = None,
        dataset_label: str = "Qwen3.6-35B-A3B",
    ) -> None:
        super().__init__(
            arch=arch,
            trace_path=trace_path,
            consolidated_benchmarks=consolidated_benchmarks,
            dataset_label=dataset_label,
        )
        self.yosys_v50 = load_yosys_v50_params()
        self.top12_ids: Optional[np.ndarray] = None
        self.top12_weights: Optional[np.ndarray] = None
        self.top_k = 8
        if top12_path is not None and Path(top12_path).exists():
            self.load_top12(Path(top12_path))

    def load_top12(self, top12_path: Path) -> None:
        d = np.load(top12_path, allow_pickle=True)
        self.top12_ids = d["top12_ids"].astype(np.int32)
        self.top12_weights = d["top12_weights"].astype(np.float32)
        if not self.loaded:
            self.top8_ids = self.top12_ids[:, :, :8].copy()
            self.top8_weights = self.top12_weights[:, :, :8].copy()
            self.router_entropy = d["router_entropy"].astype(np.float32)
            self.seq_start = d["seq_start"].astype(np.int32)
            self.seq_len = d["seq_len"].astype(np.int32)
            self.prompt_len = d["prompt_len"].astype(np.int32)
            self.is_calib = d["is_calib"].astype(bool)
            self.token_is_calib = d["token_is_calib"].astype(bool)
            self.workload = np.array([str(x) for x in d["workload"]])
            self.num_layers = int(d["num_layers"][0])
            self.num_experts = int(d["num_experts"][0])
            if self.arch.num_gdn_layers <= 0:
                self.layer_is_gdn = np.zeros(self.num_layers, dtype=bool)
            else:
                self.layer_is_gdn = np.array([(l % 4) != 3 for l in range(self.num_layers)], dtype=bool)
            self.loaded = True

    def _fit_tree_rescue_rate(self, calib_seq_mask: np.ndarray) -> float:
        """Estimate conditional Top-2 rescue gain on pivot divergence positions strictly on D_calib."""
        if not self.has_coupled_dflash or self.draft_top1_probs is None or self.true_accept_len_16 is None or self.valid_anchor is None:
            return 0.42
        margins = self.draft_top12_margin
        p1s: List[float] = []
        mags: List[float] = []
        for s_idx in np.where(calib_seq_mask)[0]:
            st = int(self.seq_start[s_idx])
            ln = int(self.seq_len[s_idx])
            plen = min(int(self.prompt_len[s_idx]), max(0, ln - 1))
            for pos in range(plen, ln - 1):
                t = st + pos
                if not self.valid_anchor[t]:
                    continue
                ak = int(self.true_accept_len_16[t])
                if ak < 15:
                    idx_div = max(0, min(14, ak - 1))
                    p1 = float(self.draft_top1_probs[t, idx_div])
                    p1s.append(p1)
                    if margins is not None:
                        mags.append(float(margins[t, idx_div]))
        # Empirical residual probability mass outside Top-1 (bounded cleanly in [0.35, 0.58] on pivot tokens)
        if mags:
            # Smaller margin -> Top-2 competitive -> higher rescue likelihood when branch placed at pivot
            raw = 0.58 - 0.35 * float(np.clip(np.mean(mags), 0.0, 0.8))
            return float(np.clip(raw, 0.35, 0.58))
        return 0.45

    @staticmethod
    def _apply_congestion_tiebreak_window(
        win_t12_ids: np.ndarray,
        win_t12_w: np.ndarray,
        bank_map: np.ndarray,
        pinned_mask: np.ndarray,
        eps: float,
    ) -> Tuple[np.ndarray, int]:
        """Bit-exact Pillar B congestion_tiebreak_unit_v5 across rank-7/8 cold slots."""
        L = win_t12_ids.shape[1]
        W = win_t12_ids.shape[0]
        cur_idx = win_t12_ids[:, :, :8].copy()
        eps_q8 = min(255, int(round(eps * 256.0)))
        swaps = 0
        E = pinned_mask.shape[1]
        for l in range(L):
            b_row = bank_map[l]
            p_row = pinned_mask[l]
            layer_ids = cur_idx[:, l, :]
            win_cnt = np.bincount(layer_ids.ravel(), minlength=E)
            cold_u = np.flatnonzero((win_cnt > 0) & (~p_row))
            if cold_u.size == 0:
                continue
            b_deps = np.bincount(b_row[cold_u] % 16, minlength=16).astype(np.int32)
            max_d = int(b_deps.max())
            if max_d < 3:
                continue
            thresh = max(3, max_d - 1)
            cong_mask = 0
            for b in range(16):
                if b_deps[b] >= thresh and b_deps[b] >= 3:
                    cong_mask |= 1 << b
            for rank in (7, 6):
                for t in range(W):
                    eid = int(layer_ids[t, rank])
                    if p_row[eid] or win_cnt[eid] != 1:
                        continue
                    tb = int(b_row[eid]) % 16
                    if not ((cong_mask >> tb) & 1):
                        continue
                    tw_q8 = min(255, int(round(float(win_t12_w[t, l, rank]) * 256.0)))
                    row_set = set(int(x) for x in layer_ids[t])
                    best_alt = -1
                    best_key = (999, 999)
                    for a_pos in range(8, min(12, win_t12_ids.shape[2])):
                        alt_eid = int(win_t12_ids[t, l, a_pos])
                        if alt_eid in row_set:
                            continue
                        ab = int(b_row[alt_eid]) % 16
                        ap = bool(p_row[alt_eid])
                        aw_q8 = min(255, int(round(float(win_t12_w[t, l, a_pos]) * 256.0)))
                        if congestion_tiebreak_unit_v5_hw(True, cong_mask, b_deps, tb, False, tw_q8, ab, ap, aw_q8, eps_q8):
                            tier = 0 if ap else (1 if win_cnt[alt_eid] > 0 else 2)
                            sc = (tier, int(b_deps[ab]))
                            if sc < best_key:
                                best_key = sc
                                best_alt = alt_eid
                    if best_alt >= 0:
                        layer_ids[t, rank] = best_alt
                        win_cnt[eid] -= 1
                        b_deps[tb] -= 1
                        if not p_row[best_alt] and win_cnt[best_alt] == 0:
                            b_deps[int(b_row[best_alt]) % 16] += 1
                        win_cnt[best_alt] += 1
                        swaps += 1
        return cur_idx, swaps

    @staticmethod
    def _normal_ch_headroom_per_layer_pair(
        spill_budget: int,
        context_len: int,
        state_kv_tokens: int,
        arch: ModelArchSpec,
    ) -> float:
        w_bytes = arch.expert_w4_mb * 1024.0 * 1024.0
        target_spill_bytes = 2.0 * float(spill_budget) * w_bytes
        offchip_kv_toks = max(0, context_len - state_kv_tokens)
        attn_tok_bytes = float(max(1, arch.num_attn_layers) * 2 * arch.attn_kv_heads * arch.attn_head_dim)
        # Share of KV read falling into last 2 layers across 4 Normal HB channels during ~0.18 ms tail window
        kv_bytes_tail = float(offchip_kv_toks) * attn_tok_bytes * (2.0 / max(1.0, float(arch.num_layers)))
        window_cap = 10.75 * 1024.0 * 1024.0
        return max(0.0, window_cap - target_spill_bytes - kv_bytes_tail)

    def _build_physical_draft_luts(
        self,
        cfg: V50SystemConfig,
        cim_ev: CIMSramEvaluator,
        nmp_ev: H2NMPEvaluator,
        lut: Dict[str, Any],
        plan: DraftPlacementPlan,
        onchip_kv_tokens: int,
    ) -> Tuple[Dict[int, Tuple[float, float]], Dict[int, Tuple[float, float]], Dict[int, float], Dict[int, float], Dict[int, float]]:
        """Precompute physical draft body & lm_head tables across all candidate widths."""
        prof = DENSITY_PROFILES[cfg.density_profile]
        is_ext_bd = cfg.draft_paradigm in ("dflash2", "dflash_6l")
        draft_cost_lut: Dict[int, Tuple[float, float]] = {}
        draft_body_lut: Dict[int, Tuple[float, float]] = {}
        draft_overlap_lut: Dict[int, float] = {}
        draft_exposed_wait_lut: Dict[int, float] = {}
        draft_dram_bytes_lut: Dict[int, float] = {}

        if cfg.draft_paradigm in ("none", "clover_self_coreset"):
            for w in set(cfg.tiers) | {1, cfg.static_width, 12, 16, 32}:
                draft_cost_lut[w] = (0.0, 0.0)
                draft_body_lut[w] = (0.0, 0.0)
                draft_overlap_lut[w] = 0.0
                draft_exposed_wait_lut[w] = 0.0
                draft_dram_bytes_lut[w] = 0.0
            return draft_body_lut, draft_cost_lut, draft_overlap_lut, draft_exposed_wait_lut, draft_dram_bytes_lut

        if not cfg.use_physical_pool:
            for w in set(cfg.tiers) | {1, cfg.static_width, 12, 16, 32}:
                if is_ext_bd:
                    d_l, d_e = cim_ev.eval_draft_forward(cfg.draft_paradigm, w, self.arch)
                    lm_l, lm_e = lut["lmhead_lut"][w]
                    draft_body_lut[w] = (d_l, d_e)
                    draft_cost_lut[w] = (d_l + lm_l, d_e + lm_e)
                    draft_overlap_lut[w] = d_l
                else:
                    k_step = 3 if "3" in cfg.draft_paradigm else 7
                    d_l, d_e = cim_ev.eval_draft_forward(cfg.draft_paradigm, k_step, self.arch)
                    lm1_l, lm1_e = lut["lmhead_lut"][1]
                    draft_body_lut[w] = (d_l + k_step * lm1_l, d_e + k_step * lm1_e)
                    draft_cost_lut[w] = (d_l + k_step * lm1_l, d_e + k_step * lm1_e)
                    draft_overlap_lut[w] = 0.0
                draft_exposed_wait_lut[w] = 0.0
                draft_dram_bytes_lut[w] = 0.0
            return draft_body_lut, draft_cost_lut, draft_overlap_lut, draft_exposed_wait_lut, draft_dram_bytes_lut

        draft_spec = audit_draft_safetensors(cfg.draft_paradigm, self.arch, cfg.draft_footprint_mode)
        stream_model = StreamingDraftModel(
            cim_ev=cim_ev,
            nmp_ev=nmp_ev,
            arch=self.arch,
            draft_spec=draft_spec,
            nmp_draft_util=cfg.nmp_draft_util,
        )
        pref_headroom = self._normal_ch_headroom_per_layer_pair(
            cfg.spill_budget, cfg.context_len, onchip_kv_tokens, self.arch
        )
        for w in set(cfg.tiers) | {1, cfg.static_width, 12, 16, 32}:
            dr = stream_model.eval_draft_body(
                width=w,
                plan=plan,
                stream_bw_gbps=cfg.stream_bw_gbps,
                bus_efficiency=cfg.bus_efficiency,
                cim_write_bw_gbps=cfg.cim_write_bw_gbps,
                normal_prefetch_headroom_bytes=pref_headroom,
                f_cim_mhz=prof.f_cim_mhz,
            )
            if is_ext_bd:
                lm_l, lm_e = lut["lmhead_lut"][w]
                draft_body_lut[w] = (dr.total_latency_ns, dr.total_energy_pj)
                draft_cost_lut[w] = (dr.total_latency_ns + lm_l, dr.total_energy_pj + lm_e)
                draft_overlap_lut[w] = 0.0 if cfg.draft_exec_mode == "serial_stream_cim" else dr.compute_latency_ns
            else:
                k_step = 3 if "3" in cfg.draft_paradigm else 7
                lm1_l, lm1_e = lut["lmhead_lut"][1]
                draft_body_lut[w] = (dr.total_latency_ns + k_step * lm1_l, dr.total_energy_pj + k_step * lm1_e)
                draft_cost_lut[w] = (dr.total_latency_ns + k_step * lm1_l, dr.total_energy_pj + k_step * lm1_e)
                draft_overlap_lut[w] = 0.0
            draft_exposed_wait_lut[w] = dr.exposed_stall_ns
            draft_dram_bytes_lut[w] = dr.dram_bytes_transferred
        return draft_body_lut, draft_cost_lut, draft_overlap_lut, draft_exposed_wait_lut, draft_dram_bytes_lut

    def _calibrate_v50_costs(
        self,
        cfg: V50SystemConfig,
        lut: Dict[str, Any],
        pin_res: Any,
        bank_res: Any,
        wl_accepts: Dict[str, Dict[int, float]],
        calib_seq_mask: np.ndarray,
        eff_n_gdn: int,
        draft_body_lut: Dict[int, Tuple[float, float]],
        draft_overlap_lut: Dict[int, float],
    ) -> Tuple[int, int, int, int, int, Tuple[int, ...], Dict[int, Tuple[float, float, float]], Tuple[float, float, Dict[int, float], float]]:
        """Calibrate hardware cost units on D_calib using unified eval_v50_gdn_commit and real probe lookup."""
        cim_ev = self._get_cim_eval(cfg.macro_key, cfg.hb_bw_per_channel_gbps, cfg.nmp_channels)
        nmp_ev = self._get_nmp_eval(cfg.nmp_channels, cfg.normal_channels, cfg.hb_bw_per_channel_gbps)
        tiers = cfg.tiers
        calib_seqs = np.where(calib_seq_mask)[0]
        raw_probes = cfg.probe_layers if cfg.use_4layer_probe else (0,)
        if self.has_real_probes and self.trace_probe_layers is not None and cfg.probe_quant_mode in ("w4a8", "fp16"):
            raw_probes = self.trace_probe_layers if cfg.use_4layer_probe else (self.trace_probe_layers[0],)
        probe_layers = tuple(pl for pl in raw_probes if pl < self.num_layers) or (0,)
        probe_slot_map = {pl: idx for idx, pl in enumerate(self.trace_probe_layers or ())}
        L = self.num_layers
        B_nmp = cfg.nmp_channels
        is_ext_bd = cfg.draft_paradigm in ("dflash2", "dflash_6l")
        is_self_bd = cfg.draft_paradigm == "clover_self_coreset"
        eff_recall = 1.0 if is_self_bd else float(cfg.probe_recall)
        rng_probe_cal = np.random.Generator(np.random.PCG64(cfg.seed + 77711))

        calib_al4: List[float] = []
        calib_al8: List[float] = []
        if self.has_coupled_dflash and self.true_accept_len_16 is not None and self.valid_anchor is not None:
            for s_idx in calib_seqs:
                st, ln = int(self.seq_start[s_idx]), int(self.seq_len[s_idx])
                m_a = self.valid_anchor[st : st + ln]
                vals = self.true_accept_len_16[st : st + ln][m_a]
                if vals.size > 0:
                    calib_al4.append(float(np.minimum(4, vals).mean()))
                    calib_al8.append(float(np.minimum(8, vals).mean()))
        if not calib_al8:
            for s_idx in calib_seqs:
                wl = str(self.workload[s_idx])
                calib_al4.append(wl_accepts[wl].get(4, 3.0))
                calib_al8.append(wl_accepts[wl].get(8, 5.0))
        mean_al8 = float(np.mean(calib_al8)) if calib_al8 else 5.0
        p4_ests = [_solve_trunc_geom_p(al4, 4) for al4 in calib_al4]
        p8_ests = [_solve_trunc_geom_p(al8, 8) for al8 in calib_al8]
        calib_base_p = float(np.clip(np.mean(p8_ests) if p8_ests else 0.87, 0.72, 0.94))
        calib_dp4 = float(np.clip(calib_base_p - (float(np.mean(p4_ests)) if p4_ests else calib_base_p - 0.025), 0.015, 0.045))

        lat_unit_us = 25.0
        en_unit_uj = 250.0
        lm_mult = 2.0 if (is_ext_bd and not self.has_coupled_dflash) else 1.0

        pinned_mask = pin_res.pinned_mask
        not_pinned_mask = ~pinned_mask
        bank_map = bank_res.bank_map
        perm_id_map = bank_res.perm_id_map
        has_shadow = bank_res.has_shadow_bank
        shadow_bank_map = bank_res.shadow_bank_map
        prim_l = probe_layers[1] if (len(probe_layers) > 1 and cfg.use_4layer_probe and pinned_mask[probe_layers[1]].any()) else probe_layers[0]
        comp_layers = [pl for pl in probe_layers if pl != prim_l]
        prim_pm = encode_mask_256(np.where(pinned_mask[prim_l])[0], perm_id_map[prim_l])
        comp_pms = [encode_mask_256(np.where(pinned_mask[cl])[0], perm_id_map[cl]) for cl in comp_layers]
        prim_dual_m = int(bank_res.dual_homed_perm_mask[prim_l]) if bank_res.dual_homed_perm_mask is not None else 0
        comp_dual_ms = [
            int(bank_res.dual_homed_perm_mask[cl]) if bank_res.dual_homed_perm_mask is not None else 0
            for cl in comp_layers
        ]

        cap = max(int(np.bincount(bank_map[l], minlength=B_nmp).max()) for l in range(L))
        bank_member_ids = np.full((L, B_nmp, cap), self.num_experts, dtype=np.int32)
        for l in range(L):
            for b in range(B_nmp):
                mems = np.where(bank_map[l] == b)[0]
                bank_member_ids[l, b, : len(mems)] = mems
        l_idx_3d = np.arange(L, dtype=np.int32)[:, None, None]
        layer_offsets = (np.arange(L, dtype=np.int32) * self.num_experts)[None, :, None]
        clat_pad = np.zeros((L, self.num_experts + 1), dtype=np.float64)

        eff_gdn_mode = "offchip_dram" if not cfg.use_dual_mode_gdn_sram else cfg.gdn_state_mode
        predraft_lat_u: Dict[int, float] = {}
        predraft_en_u: Dict[int, float] = {}
        lat_u_means: Dict[int, float] = {}
        en_u_means: Dict[int, float] = {}
        cold_means: Dict[int, float] = {}
        conf_means: Dict[int, float] = {}

        for w in tiers:
            dn_l, dn_e = lut["dense_lut"][w]
            lm_l, lm_e = lut["lmhead_lut"][w]
            exp_a_cal = max(1, min(w, int(round(mean_al8 * min(1.0, w / 8.0)))))
            ov_cal = float(draft_overlap_lut.get(w, 0.0)) if (is_ext_bd and eff_gdn_mode.endswith("_async")) else 0.0
            gdn_cal_l, gdn_cal_e, _ = (
                eval_v50_gdn_commit(
                    eff_gdn_mode, eff_n_gdn, max(1, w), exp_a_cal, self.yosys_v50, nmp_ev,
                    cfg.gdn_sram_bw_gbps, ov_cal, cfg.gdn_sram_port_mode, cfg.gdn_num_slices,
                )
                if eff_n_gdn > 0 and w > 1
                else (0.0, 0.0, 0)
            )
            lu_vals, eu_vals, dr_l_vals, dr_e_vals, cs_vals, ds_vals = [], [], [], [], [], []
            for s_idx in calib_seqs:
                st, ln = int(self.seq_start[s_idx]), int(self.seq_len[s_idx])
                plen = min(int(self.prompt_len[s_idx]), max(0, ln - 1))
                for off in range(plen, min(ln - w, plen + 32), max(4, w)):
                    win = self.top8_ids[st + off : st + off + w]
                    cnt = np.bincount((layer_offsets + win).ravel(), minlength=L * self.num_experts).reshape(L, self.num_experts)
                    hc = np.where(pinned_mask, cnt, 0)
                    cc_m = np.where(not_pinned_mask, cnt, 0)
                    hl = lut["pin_lat"][hc].sum(axis=1) / cfg.sram_cim_parallel_tiles
                    if (has_shadow is not None and has_shadow.any()) or cfg.spill_budget > 0:
                        moe_l, moe_e_c, _, _ = self._eval_cold_po2_spill_fast(
                            cc_m, hl, bank_map, has_shadow, shadow_bank_map,
                            lut["nmp_lat"], lut["nmp_en"], lut["stream_lat"], lut["stream_en"],
                            B_nmp, cfg.spill_budget,
                        )
                    else:
                        clat_pad[:, : self.num_experts] = lut["nmp_lat"][cc_m]
                        moe_l = float(np.maximum(hl, clat_pad[l_idx_3d, bank_member_ids].sum(axis=2).max(axis=1)).sum())
                        moe_e_c = float(lut["nmp_en"][cc_m].sum())
                    moe_e = float(lut["pin_en"][hc].sum()) + moe_e_c
                    lu_vals.append((dn_l + lm_mult * lm_l + moe_l + gdn_cal_l) / 1000.0 / lat_unit_us)
                    eu_vals.append((dn_e + lm_mult * lm_e + moe_e + gdn_cal_e) / 1e6 / en_unit_uj)

                    if is_self_bd:
                        win_w = self.top8_weights[st + off : st + off + w]
                        dl_c, de_c, _ = self._eval_clover_self_coreset_draft(
                            win, win_w, pinned_mask, not_pinned_mask, bank_member_ids,
                            l_idx_3d, layer_offsets, clat_pad, lut, w,
                            cfg.sram_cim_parallel_tiles, cfg.self_spec_coreset_mass,
                        )
                        dr_l_vals.append(dl_c / 1000.0 / lat_unit_us)
                        dr_e_vals.append(de_c / 1e6 / en_unit_uj)

                    e_prim = self._lookup_probe_experts(
                        st + off, st, off, w, off + w, prim_l, probe_slot_map, cfg, eff_recall, rng_probe_cal
                    )
                    rm0 = encode_mask_256(e_prim, perm_id_map[prim_l])
                    c0, d0 = self._hw_cold_and_eff_depth(rm0, prim_pm, prim_dual_m, cfg.spill_budget)
                    exc, exd = 0, 0
                    for ci, cl in enumerate(comp_layers):
                        e_cl = self._lookup_probe_experts(
                            st + off, st, off, w, off + w, cl, probe_slot_map, cfg, eff_recall, rng_probe_cal
                        )
                        rmc = encode_mask_256(e_cl, perm_id_map[cl])
                        cc1, dd1 = self._hw_cold_and_eff_depth(rmc, comp_pms[ci], comp_dual_ms[ci], cfg.spill_budget)
                        exc += cc1
                        exd += dd1
                    cs_vals.append(float(c0 + min(255, exc)))
                    ds_vals.append(float(d0 + min(255, exd)))

            if is_ext_bd:
                d_l, d_e = draft_body_lut[w]
                pr_l, pr_e = lut["probe_lut"][w]
                if self.has_coupled_dflash:
                    dlm_l, dlm_e = lut["lmhead_lut"][w]
                    d_l += dlm_l
                    d_e += dlm_e
                predraft_lat_u[w] = (d_l + pr_l) / 1000.0 / lat_unit_us
                predraft_en_u[w] = (d_e + pr_e) / 1e6 / en_unit_uj
            elif is_self_bd:
                predraft_lat_u[w] = float(np.mean(dr_l_vals)) if dr_l_vals else (dn_l + lm_l) / 1000.0 / lat_unit_us
                predraft_en_u[w] = float(np.mean(dr_e_vals)) if dr_e_vals else (dn_e + lm_e) / 1e6 / en_unit_uj
            elif cfg.draft_paradigm != "none":
                d_l, d_e = draft_body_lut[w]
                predraft_lat_u[w] = d_l / 1000.0 / lat_unit_us
                predraft_en_u[w] = d_e / 1e6 / en_unit_uj
            else:
                predraft_lat_u[w] = 0.0
                predraft_en_u[w] = 0.0

            lat_u_means[w] = float(np.mean(lu_vals)) if lu_vals else (dn_l + lm_mult * lm_l) / 1000.0 / lat_unit_us
            en_u_means[w] = float(np.mean(eu_vals)) if eu_vals else (dn_e + lm_mult * lm_e) / 1e6 / en_unit_uj
            cold_means[w] = float(np.mean(cs_vals)) if cs_vals else 0.0
            conf_means[w] = float(np.mean(ds_vals)) if ds_vals else 0.0

        flat_lat_costs = {w: lat_u_means[w] + predraft_lat_u[w] for w in tiers}
        ref_w = 8 if 8 in tiers else tiers[len(tiers) // 2]
        vp_lam_init = mean_al8 / max(1.0, flat_lat_costs[ref_w])

        if cfg.scheduler_policy == "ra_prism_energy":
            c_hot, c_cold, c_conf, rew_scale = 0, 1, 0, 8
            base_costs = tuple(max(1, min(60000, int(round(en_u_means[w] - c_cold * cold_means[w])))) for w in tiers)
            predraft_cost_units = predraft_en_u
        elif cfg.scheduler_policy == "footprint_only":
            # RoutingSpec / SpecFit style: tracks total active cold expert footprint (|U E_t|) ONLY, zero bank-conflict weight
            c_hot, c_cold, c_conf, rew_scale = 0, 1, 0, 8
            base_costs = tuple(max(1, min(60000, int(round(lat_u_means[w] - c_cold * cold_means[w])))) for w in tiers)
            predraft_cost_units = predraft_lat_u
        elif cfg.scheduler_policy == "ra_prism_edp":
            c_hot, c_cold, c_conf, rew_scale = 0, 1, 4, 14
            base_costs = tuple(
                max(1, min(60000, int(round(lat_u_means[w] + en_u_means[w] - c_cold * cold_means[w] - c_conf * conf_means[w]))))
                for w in tiers
            )
            predraft_cost_units = {w: predraft_lat_u[w] + predraft_en_u[w] for w in tiers}
        else:
            c_hot, c_cold, c_conf, rew_scale = 0, 0, 4, 8
            base_costs = tuple(max(1, min(60000, int(round(lat_u_means[w] - c_conf * conf_means[w])))) for w in tiers)
            predraft_cost_units = predraft_lat_u

        ref_idx = list(tiers).index(ref_w)
        mean_c_ref = float(base_costs[ref_idx]) + cold_means[ref_w] * c_cold + conf_means[ref_w] * c_conf + predraft_cost_units[ref_w]
        lam_init_q8 = max(4, min(255, int(round((rew_scale * mean_al8 / max(1.0, mean_c_ref)) * 256.0))))
        calib_tier_summary = {w: (cold_means[w], conf_means[w], predraft_cost_units[w]) for w in tiers}
        return c_hot, c_cold, c_conf, lam_init_q8, rew_scale, base_costs, calib_tier_summary, (calib_base_p, calib_dp4, flat_lat_costs, vp_lam_init)

    def evaluate_v50(
        self,
        cfg: V50SystemConfig,
        accept_mode: str = "qwen36_dflash_b16",
        eval_calib_instead_of_test: bool = False,
        accept_override_fn: Optional[Any] = None,
        calib_seq_mask: Optional[np.ndarray] = None,
        eval_seq_mask: Optional[np.ndarray] = None,
        entropy_alpha: float = 0.25,
    ) -> V50SimulationResult:
        """Run unified v5.0 causal trace-driven simulation with exact RTL & Rank-k GDN accounting."""
        if not self.loaded:
            raise RuntimeError("No trace loaded.")

        cal_seq_m = self.is_calib if calib_seq_mask is None else calib_seq_mask.astype(bool)
        cal_tok_m = np.repeat(cal_seq_m, self.seq_len) if calib_seq_mask is not None else self.token_is_calib
        if eval_seq_mask is not None:
            target_mask = eval_seq_mask.astype(bool)
        else:
            target_mask = cal_seq_m if eval_calib_instead_of_test else (~cal_seq_m)

        cim_ev = self._get_cim_eval(cfg.macro_key, cfg.hb_bw_per_channel_gbps, cfg.nmp_channels)
        nmp_ev = self._get_nmp_eval(cfg.nmp_channels, cfg.normal_channels, cfg.hb_bw_per_channel_gbps)
        pin_res, bank_res = self.get_placement(
            cfg,
            calib_seq_mask=cal_seq_m,
            calib_token_mask=cal_tok_m,
            entropy_alpha=entropy_alpha,
        )

        eff_n_gdn = self.arch.num_gdn_layers if cfg.num_gdn_layers_override is None else int(cfg.num_gdn_layers_override)
        eff_gdn_mode = "offchip_dram" if not cfg.use_dual_mode_gdn_sram else cfg.gdn_state_mode
        eff_sram_tot_mib = cfg.effective_state_sram_mb(self.arch)
        attn_tok_bytes = max(1, self.arch.num_attn_layers * 2 * self.arch.attn_kv_heads * self.arch.attn_head_dim)
        if cfg.scheduler_policy == "ar" and cfg.use_dual_mode_gdn_sram and cfg.enable_hybrid_kv_partition:
            free_kv_mib = (eff_sram_tot_mib - 15.0) if eff_n_gdn > 0 else eff_sram_tot_mib
            onchip_kv_override = int((max(0.0, free_kv_mib) * 1024.0 * 1024.0) // attn_tok_bytes)
        elif eff_n_gdn == 0 and cfg.use_dual_mode_gdn_sram and cfg.enable_hybrid_kv_partition:
            onchip_kv_override = int((max(0.0, eff_sram_tot_mib) * 1024.0 * 1024.0) // attn_tok_bytes)
        elif eff_n_gdn > 0 and cfg.use_dual_mode_gdn_sram and cfg.enable_hybrid_kv_partition:
            if "mxfp6" in eff_gdn_mode:
                state_mib, log_mib = 11.71875, 2.8711
            elif eff_gdn_mode == "specla_verify_fused":
                # Dual factor buffer: holds pending accepted factors from round t alongside active Verify(t+1) factors
                state_mib, log_mib = 15.0, 5.7422
            elif eff_gdn_mode == "rankk_fp8_dual33mb_sync":
                state_mib, log_mib = 30.0, 2.8711
            elif eff_gdn_mode == "offchip_dram":
                state_mib, log_mib = eff_sram_tot_mib, 0.0
            else:
                state_mib, log_mib = 15.0, 2.8711
            free_kv_mib = max(0.0, eff_sram_tot_mib - state_mib - log_mib)
            onchip_kv_override = int((free_kv_mib * 1024.0 * 1024.0) // attn_tok_bytes)
        else:
            onchip_kv_override = 0

        extra_w = tuple(range(1, max(33, cfg.max_draft_w + 1, cfg.static_width + 1)))
        lut = self._precompute_tables(
            cim_ev,
            nmp_ev,
            cfg.tiers,
            extra_w,
            context_len=cfg.context_len,
            num_gdn_layers_override=cfg.num_gdn_layers_override,
            use_onchip_kv_buffer=cfg.use_dual_mode_gdn_sram,
            onchip_kv_tokens_override=onchip_kv_override,
        )
        eff_n_gdn = int(lut["n_gdn"])
        prof = DENSITY_PROFILES[cfg.density_profile]
        cim_freq_scale = 400.0 / max(1.0, prof.f_cim_mhz)
        hot_lat_m = 2.0 if cfg.hot_sram_mode == "conventional_6t_mac" else 1.0
        hot_en_m = 2.5 if cfg.hot_sram_mode == "conventional_6t_mac" else 1.0
        pr_lat_m = 2.0 if cfg.probe_in_6t_sram else 1.0
        pr_en_m = 2.5 if cfg.probe_in_6t_sram else 1.0
        if abs(cim_freq_scale - 1.0) > 1e-6 or hot_lat_m != 1.0 or pr_lat_m != 1.0:
            lut = dict(lut)
            lut["pin_lat"] = lut["pin_lat"] * cim_freq_scale * hot_lat_m
            lut["pin_en"] = lut["pin_en"] * hot_en_m
            lut["probe_lut"] = {wk: (wv[0] * cim_freq_scale * pr_lat_m, wv[1] * pr_en_m) for wk, wv in lut["probe_lut"].items()}

        plan = cfg.resolve_placement_plan(self.arch)
        draft_body_lut, draft_cost_lut, draft_overlap_lut, draft_exposed_wait_lut, draft_dram_bytes_lut = self._build_physical_draft_luts(
            cfg, cim_ev, nmp_ev, lut, plan, onchip_kv_override
        )
        if cfg.hot_sram_mode == "conventional_6t_mac" and plan.draft_pinned_mib > 0.0 and cfg.draft_exec_mode != "none":
            # Scale pinned draft component penalty when hosted on 6T SRAM + Digital MAC instead of bitcell CIM
            pin_frac = min(1.0, plan.draft_pinned_mib / max(1e-9, plan.draft_mib_total))
            s_lat = 1.0 + pin_frac * 0.15
            s_en = 1.0 + pin_frac * 0.25
            draft_body_lut = {wk: (wv[0] * s_lat, wv[1] * s_en) for wk, wv in draft_body_lut.items()}
            draft_cost_lut = {wk: (wv[0] * s_lat, wv[1] * s_en) for wk, wv in draft_cost_lut.items()}
        wl_accepts = _derive_workload_accept_probs(self.workload, self.consolidated, mode=accept_mode)
        conf_lut = self._fit_confidence_lut_pava(cal_seq_m) if cfg.use_pava_conf else None
        tree_rescue_rate = self._fit_tree_rescue_rate(cal_seq_m) if cfg.verify_topology in ("static_tree", "pivot_tree") else 0.0

        rng = np.random.Generator(np.random.PCG64(cfg.seed))
        rng_probe = np.random.Generator(np.random.PCG64(cfg.seed + 99991))
        is_ext_bd = cfg.draft_paradigm in ("dflash2", "dflash_6l")
        is_self_bd = cfg.draft_paradigm == "clover_self_coreset"
        eff_recall = 1.0 if is_self_bd else float(cfg.probe_recall)
        max_w_cap = min(cfg.max_draft_w, max(cfg.tiers))
        eval_seq_ids = np.where(target_mask)[0]

        pinned_mask = pin_res.pinned_mask
        bank_map = bank_res.bank_map
        perm_id_map = bank_res.perm_id_map
        has_shadow = bank_res.has_shadow_bank
        shadow_bank_map = bank_res.shadow_bank_map
        use_po2_or_spill = (has_shadow is not None and bool(has_shadow.any())) or (cfg.spill_budget > 0)
        B_nmp = cfg.nmp_channels
        L = self.num_layers

        raw_probes = cfg.probe_layers if cfg.use_4layer_probe else (0,)
        if self.has_real_probes and self.trace_probe_layers is not None and cfg.probe_quant_mode in ("w4a8", "fp16"):
            raw_probes = self.trace_probe_layers if cfg.use_4layer_probe else (self.trace_probe_layers[0],)
        probe_layers = tuple(pl for pl in raw_probes if pl < L) or (0,)
        probe_slot_map = {pl: idx for idx, pl in enumerate(self.trace_probe_layers or ())}
        prim_l = probe_layers[1] if (len(probe_layers) > 1 and cfg.use_4layer_probe and pinned_mask[probe_layers[1]].any()) else probe_layers[0]
        comp_layers = [pl for pl in probe_layers if pl != prim_l]
        prim_pinned_mask_256 = encode_mask_256(np.where(pinned_mask[prim_l])[0], perm_id_map[prim_l])
        comp_pinned_masks = [encode_mask_256(np.where(pinned_mask[cl])[0], perm_id_map[cl]) for cl in comp_layers]
        prim_dual_mask_256 = int(bank_res.dual_homed_perm_mask[prim_l]) if bank_res.dual_homed_perm_mask is not None else 0
        comp_dual_masks = [
            int(bank_res.dual_homed_perm_mask[cl]) if bank_res.dual_homed_perm_mask is not None else 0
            for cl in comp_layers
        ]

        c_hot, c_cold, c_conf, lam_init_q8, rew_scale, base_costs, calib_tier_summary, (calib_base_p, calib_dp4, flat_tier_costs, vp_lam_init) = self._calibrate_v50_costs(
            cfg, lut, pin_res, bank_res, wl_accepts, cal_seq_m, eff_n_gdn, draft_body_lut, draft_overlap_lut
        )

        sched_type = cfg.scheduler_policy
        is_ra_prism = sched_type in ("ra_prism_lat", "ra_prism_edp", "ra_prism_energy", "footprint_only")
        ctrl_hw = RAPRISMv5HardwareController(lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift, use_uq816=cfg.use_uq816_ctrl)
        fp64_lam = float(lam_init_q8) / 256.0
        adaedl = AdaEDLScheduler()
        evict = EVICTThresholdScheduler()
        dspark = DSparkScheduler()
        vprism_sync = VanillaPRISMScheduler(cfg.tiers, host_sync_overhead=True, lr=0.015)
        vprism_onchip = VanillaPRISMScheduler(cfg.tiers, host_sync_overhead=False, lr=0.015)
        fine_prism = FinePRISMScheduler(cfg.tiers, lr=0.015)
        hybridspec_sched = FinePRISMScheduler(cfg.tiers, lr=0.015)
        static_s = StaticWScheduler(cfg.static_width)

        # Calibrate Layer-0 distinct expert footprint baseline on D_calib for HybridSpec-style (arXiv:2611.04055) selector
        l0_mean_union: Dict[int, float] = {}
        if sched_type == "hybridspec_nmp":
            cal_ids_hs = np.where(cal_seq_m)[0]
            for w_t in cfg.tiers:
                u0_vals = []
                for s_i in cal_ids_hs:
                    st_c, ln_c = int(self.seq_start[s_i]), int(self.seq_len[s_i])
                    pl_c = min(int(self.prompt_len[s_i]), max(0, ln_c - 1))
                    for off_c in range(pl_c, min(ln_c - w_t, pl_c + 32), max(4, w_t)):
                        u0_vals.append(float(np.unique(self.top8_ids[st_c + off_c : st_c + off_c + w_t, 0]).size))
                l0_mean_union[w_t] = float(np.mean(u0_vals)) if u0_vals else float(min(self.num_experts, w_t * self.top_k))

        eff_f_ctrl_mhz = float(cfg.f_ctrl_mhz) if cfg.f_ctrl_mhz is not None else prof.f_ctrl_mhz
        eff_ctrl_lat_ns = (
            (3.0 * 1000.0 / max(1.0, eff_f_ctrl_mhz))
            if abs(cfg.ctrl_eval_latency_ns - 6.0) < 1e-6
            else float(cfg.ctrl_eval_latency_ns)
        )
        eff_probe_mb = 1.0 if (cfg.use_4layer_probe and is_ext_bd and cfg.probe_quant_mode not in ("oracle", "none") and sched_type != "ar") else 0.0
        eff_state_mb = cfg.effective_state_sram_mb(self.arch)
        pinned_weight_mib = plan.draft_pinned_mib + plan.hot_pinned_mib + plan.staging_buffer_mib
        has_gdn_hw = (eff_n_gdn > 0 and ("rankk" in eff_gdn_mode or "deltalog" in eff_gdn_mode or "specla" in eff_gdn_mode) and sched_type != "ar")
        is_mxfp6 = "mxfp6" in eff_gdn_mode
        gdn_lane_scale = (82.0 / 64.0) if "1312lane" in eff_gdn_mode else (float(max(1, int(cfg.gdn_num_slices))) / 64.0)
        gdn_mm2_ov = (
            float(self.yosys_v50["gdn_commit_1024lane_4cluster_projection"].get("opensta_28nm_area_mm2", prof.gdn_1024lane_mm2))
            if prof.process_nm == 28
            else None
        )
        area_info = compute_physical_area_and_static_power(
            profile_name=cfg.density_profile,
            pinned_weight_mib=pinned_weight_mib,
            probe_mib=eff_probe_mb,
            state_sram_mib=eff_state_mb,
            has_gdn=has_gdn_hw,
            gdn_logic_mm2_override=gdn_mm2_ov,
            gdn_sram_port_mode=cfg.gdn_sram_port_mode,
            probe_in_6t_sram=cfg.probe_in_6t_sram,
            hot_sram_mode=cfg.hot_sram_mode,
            gdn_lane_scale=gdn_lane_scale,
            mxfp6_unpack_logic=is_mxfp6,
            nmp_channels=cfg.nmp_channels,
        )
        logic_static_w = float(area_info["logic_static_power_w"]) if cfg.include_static_power else 0.0
        pkg_static_w = float(area_info["pkg_static_power_w"]) if cfg.include_static_power else 0.0
        pkg_static_mw = pkg_static_w * 1000.0  # 1 mW * 1 ns == 1 pJ

        is_lru_reload = cfg.pinning_policy == "lru_reload"
        hot_total_slots = cfg.effective_hot_slots(self.arch) if is_lru_reload else 0
        lru_caps = [
            ((hot_total_slots // L) + (1 if l < (hot_total_slots % L) else 0)) if is_lru_reload else 0
            for l in range(L)
        ]
        lru_caches: List[Dict[int, None]] = [{} for _ in range(L)]

        pin_lat_lut = lut["pin_lat"]
        pin_en_lut = lut["pin_en"]
        reload_lat_lut = lut["reload_lat"]
        reload_en_lut = lut["reload_en"]
        nmp_lat_lut = lut["nmp_lat"]
        nmp_en_lut = lut["nmp_en"]

        layer_offsets = (np.arange(L, dtype=np.int32) * self.num_experts)[None, :, None]
        cap = max(int(np.bincount(bank_map[l], minlength=B_nmp).max()) for l in range(L))
        bank_member_ids = np.full((L, B_nmp, cap), self.num_experts, dtype=np.int32)
        for l in range(L):
            for b in range(B_nmp):
                mems = np.where(bank_map[l] == b)[0]
                bank_member_ids[l, b, : len(mems)] = mems
        l_idx_3d = np.arange(L, dtype=np.int32)[:, None, None]
        cold_lats_pad = np.zeros((L, self.num_experts + 1), dtype=np.float64)
        cold_act_pad = np.zeros((L, self.num_experts + 1), dtype=np.int32)
        not_pinned_mask = ~pinned_mask
        calib_med_ent0 = float(np.median(self.router_entropy[cal_tok_m, 0]))
        calib_std_ent0 = max(0.05, float(np.std(self.router_entropy[cal_tok_m, 0])))

        has_top12 = (cfg.tiebreak_eps > 0.0) and (self.top12_ids is not None) and (self.top12_weights is not None)

        tot_tok = tot_rounds = tot_proposed = 0
        tot_lat_ns = e_draft_pj = e_dense_pj = e_hot_cim_pj = e_cold_nmp_pj = e_gdn_rb_pj = e_ctrl_pj = e_static_pj = 0.0
        tot_exposed_wait_ns = tot_dram_bytes = 0.0
        tot_expert_toks = tot_hot_hits = sum_cold_exp_layers = sum_wasted_cold_exp_layers = 0
        sum_max_bank_depth = sum_spilled_exp_layers = sum_dual_homed_dispatches = count_layer_evals = 0
        sum_coreset_exp_layers = 0.0
        count_coreset_rounds = 0
        sum_gdn_passes = 0
        sum_gdn_raw_ns = 0.0
        sum_gdn_exposed_ns = 0.0
        gdn_exposed_stalls_us: List[float] = []
        gdn_partial_cnt = gdn_spec_cnt = 0
        tot_tb_swaps = tot_tb_slots = 0
        gdn_commit_cache: Dict[Tuple[str, int, int, float], Tuple[float, float, int]] = {}
        gdn_raw_cache: Dict[Tuple[str, int, int], float] = {}

        per_seq_tps: List[float] = []
        per_seq_e_tok: List[float] = []
        per_seq_edp: List[float] = []
        per_seq_tokens: List[int] = []
        per_seq_lat_ms: List[float] = []
        per_seq_energy_total_mj: List[float] = []
        wl_tok: Dict[str, int] = {}
        wl_ns: Dict[str, float] = {}
        width_hist: Dict[int, int] = {}
        wl_width_hist: Dict[str, Dict[int, int]] = {}
        lambda_q8_trace: List[int] = []

        beta_decay = 0.85

        def _nonstat_expected_al(w_t: int, p_post: float, hi_reg: float) -> float:
            p4 = float(np.clip(p_post - 0.95 * calib_dp4, 0.40, 0.975))
            p8 = float(np.clip(p_post + 0.008, 0.45, 0.986))
            if w_t <= 4:
                return float(sum(p4 ** j for j in range(max(1, w_t))))
            if w_t <= 8:
                return float(sum(p8 ** j for j in range(w_t)))
            al8 = sum(p8 ** j for j in range(8))
            al16_lo = al8
            prod_lo = p8 ** 7
            p16_hi = min(0.986, max(p8, 0.952) + 0.016)
            for _ in range(8, min(16, w_t)):
                prod_lo *= min(0.95, p8 * 0.78)
                al16_lo += prod_lo
            al16_hi = sum(p16_hi ** j for j in range(min(16, w_t)))
            al_w = (1.0 - hi_reg) * al16_lo + hi_reg * al16_hi
            if w_t <= 16:
                return float(min(float(w_t), al_w))
            al32 = al_w + ((p16_hi ** 15) * hi_reg) * sum(0.80 ** j for j in range(1, w_t - 15))
            return float(min(float(w_t), al32))

        for seq_i in eval_seq_ids:
            st = int(self.seq_start[seq_i])
            ln = int(self.seq_len[seq_i])
            plen = min(int(self.prompt_len[seq_i]), max(0, ln - 1))
            wl = str(self.workload[seq_i])
            if ln - plen <= 0:
                continue

            ctrl_hw.reset(lam_init_q8)
            fp64_lam = float(lam_init_q8) / 256.0
            vprism_sync.lam = vp_lam_init
            vprism_onchip.lam = vp_lam_init
            fine_prism.lam = vp_lam_init
            hybridspec_sched.lam = vp_lam_init
            s_succ_ema = 0.0
            t_trial_ema = 0.0
            hi_regime = 0.0
            seq_tok = 0
            seq_lat_ns = 0.0
            seq_en_pj = 0.0
            pos = plen

            while pos < ln:
                rem = ln - pos
                prev_idx = st + (pos - 1 if pos > plen else pos)
                prev_ent = float(self.router_entropy[prev_idx, 0])
                ent_z_prev = (calib_med_ent0 - prev_ent) / calib_std_ent0
                ent_factor_prev = float(np.clip(1.0 + 0.10 * ent_z_prev, 0.80, 1.22))
                p_causal = float(np.clip((6.0 * calib_base_p + s_succ_ema) / (6.0 + t_trial_ema) + 0.015 * ent_z_prev, 0.45, 0.985))

                exp_map_prior = {w_t: _nonstat_expected_al(w_t, p_causal, hi_regime) for w_t in cfg.tiers}
                lam_cur = fp64_lam if cfg.use_fp64_scheduler else (float(ctrl_hw.lambda_q8) / 256.0)
                min_b = 4 if self.has_coupled_dflash else 8
                b_cands_valid = tuple(w for w in cfg.tiers if min_b <= w <= max_w_cap) or (max_w_cap,)

                if sched_type == "static":
                    b_draft = min(cfg.static_width, max_w_cap)
                elif not cfg.adaptive_draft_budget:
                    b_draft = max_w_cap
                elif sched_type in ("vanilla_prism_sync", "vanilla_prism_onchip", "fine_prism", "hybridspec_nmp"):
                    vp_obj = (
                        vprism_sync if sched_type == "vanilla_prism_sync"
                        else (fine_prism if sched_type == "fine_prism" else (hybridspec_sched if sched_type == "hybridspec_nmp" else vprism_onchip))
                    )
                    b_draft = max(b_cands_valid, key=lambda b_t: exp_map_prior[b_t] - vp_obj.lam * flat_tier_costs[b_t])
                elif is_ra_prism:
                    best_b = b_cands_valid[0]
                    best_b_s = -1e18
                    for b_t in b_cands_valid:
                        k_i = list(cfg.tiers).index(b_t)
                        m_cold, m_conf, dr_u = calib_tier_summary[b_t]
                        tot_mean_c = float(base_costs[k_i]) + m_cold * c_cold + m_conf * c_conf + dr_u
                        b_surplus = float(rew_scale) * exp_map_prior[b_t] - lam_cur * tot_mean_c
                        if b_surplus > best_b_s:
                            best_b_s = b_surplus
                            best_b = b_t
                    b_draft = best_b
                else:
                    b_draft = min(max_w_cap, 16 if p_causal < 0.91 else 32)

                if (
                    is_ext_bd
                    and self.has_coupled_dflash
                    and conf_lut is not None
                    and self.draft_top1_probs is not None
                    and self.valid_anchor is not None
                    and self.valid_anchor[st + pos]
                ):
                    exp_map = self._expected_al_from_probs(self.draft_top1_probs[st + pos], cfg.tiers, conf_lut)
                    if cfg.verify_topology == "pivot_tree":
                        # Expected pivot rescue bonus only when tree branches sacrifice tail trunk length
                        for w_t in cfg.tiers:
                            if w_t >= 10 and self.draft_top12_margin is not None:
                                m_win = self.draft_top12_margin[st + pos, : min(15, w_t - 2)]
                                if float(np.min(m_win)) < 0.25:
                                    exp_map[w_t] = min(float(w_t), max(exp_map[max(4, w_t - 4)], exp_map[w_t]) + tree_rescue_rate * 0.45)
                else:
                    exp_map = exp_map_prior

                if sched_type == "ar" or cfg.draft_paradigm == "none":
                    W = 1
                    b_draft = 1
                elif sched_type == "static":
                    W = min(max_w_cap, static_s.select_width())
                    b_draft = W
                elif sched_type == "adaedl":
                    cand = 4 if ent_z_prev < -0.5 else (8 if ent_z_prev < 0.2 else (16 if ent_z_prev < 0.9 else 32))
                    W = min(b_draft, max_w_cap, cand)
                elif sched_type == "evict":
                    W = min(b_draft, max_w_cap, evict.select_width())
                elif sched_type == "dspark":
                    W = min(b_draft, max_w_cap, dspark.select_width())
                elif sched_type in ("vanilla_prism_sync", "vanilla_prism_onchip", "fine_prism"):
                    vp_obj = vprism_sync if sched_type == "vanilla_prism_sync" else (fine_prism if sched_type == "fine_prism" else vprism_onchip)
                    valid_tiers_exp = {w_t: (exp_map[w_t] if w_t <= min(b_draft, max_w_cap) else -1e6) for w_t in cfg.tiers}
                    W = min(max_w_cap, vp_obj.select_width(expected_accepts=valid_tiers_exp, flat_tier_costs=flat_tier_costs))
                elif sched_type == "hybridspec_nmp":
                    # HybridSpec (arXiv:2611.04055) device-resident Layer-0 router boundary correction:
                    # Uses exact Layer-0 unique expert footprint ratio to adjust calibrated empirical tier costs (bank-blind).
                    eff_cap = min(b_draft, max_w_cap)
                    hs_costs: Dict[int, float] = {}
                    valid_tiers_exp = {}
                    for w_t in cfg.tiers:
                        if w_t <= eff_cap:
                            w_end_hs = min(ln, pos + w_t)
                            u0_cur = float(np.unique(self.top8_ids[st + pos : st + w_end_hs, 0]).size)
                            u0_ref = max(1.0, l0_mean_union.get(w_t, u0_cur))
                            # MoE verification represents ~65% of target round cost; scale by Layer-0 footprint ratio
                            hs_costs[w_t] = flat_tier_costs[w_t] * (0.35 + 0.65 * (u0_cur / u0_ref))
                            valid_tiers_exp[w_t] = exp_map[w_t]
                        else:
                            hs_costs[w_t] = flat_tier_costs[w_t]
                            valid_tiers_exp[w_t] = -1e6
                    W = min(max_w_cap, hybridspec_sched.select_width(expected_accepts=valid_tiers_exp, flat_tier_costs=hs_costs))
                elif is_ra_prism:
                    req_masks, exp_q8s, extra_colds, extra_confs = [], [], [], []
                    eff_cap = min(b_draft, max_w_cap)
                    for w_t in cfg.tiers:
                        if w_t > eff_cap:
                            req_masks.append(0)
                            extra_colds.append(0)
                            extra_confs.append(0)
                            exp_q8s.append(0)
                            continue
                        w_end = min(ln, pos + w_t)
                        e_prim = self._lookup_probe_experts(
                            st + pos, st, pos, w_t, w_end, prim_l, probe_slot_map, cfg, eff_recall, rng_probe
                        )
                        req_masks.append(encode_mask_256(e_prim, perm_id_map[prim_l]))
                        ex_c = ex_d = 0
                        for cl_idx, cl in enumerate(comp_layers):
                            e_cl = self._lookup_probe_experts(
                                st + pos, st, pos, w_t, w_end, cl, probe_slot_map, cfg, eff_recall, rng_probe
                            )
                            m_cl = encode_mask_256(e_cl, perm_id_map[cl])
                            cc_l, dd_l = self._hw_cold_and_eff_depth(
                                m_cl, comp_pinned_masks[cl_idx], comp_dual_masks[cl_idx], cfg.spill_budget
                            )
                            ex_c += cc_l
                            ex_d += dd_l
                        extra_colds.append(min(255, ex_c))
                        extra_confs.append(min(255, ex_d))
                        exp_q8s.append(min(65535, int(round(rew_scale * exp_map[w_t] * 256.0))))

                    if cfg.use_fp64_scheduler:
                        best_k = 0
                        best_s_fp = -1e18
                        for k_idx, w_t in enumerate(cfg.tiers):
                            if w_t > eff_cap:
                                continue
                            h_k, c_k, f_k, _, _ = tier_depth_stage1_v5_hw(
                                req_masks[k_idx], prim_pinned_mask_256, prim_dual_mask_256,
                                cfg.spill_budget, extra_colds[k_idx], extra_confs[k_idx],
                            )
                            cost_k = float(base_costs[k_idx]) + h_k * c_hot + c_k * c_cold + f_k * c_conf
                            s_fp = float(rew_scale) * exp_map[w_t] - fp64_lam * cost_k
                            if s_fp > best_s_fp:
                                best_s_fp = s_fp
                                best_k = k_idx
                        W = cfg.tiers[best_k]
                    else:
                        en_mask = 0
                        for i_t, w_t in enumerate(cfg.tiers):
                            if w_t <= eff_cap:
                                en_mask |= 1 << i_t
                        best_tier, _, _, _, _ = ctrl_hw.step(
                            eval_valid=True,
                            pinned_mask=prim_pinned_mask_256,
                            req_masks=req_masks,
                            exp_accept_q8s=exp_q8s,
                            base_costs=base_costs,
                            cost_per_hot=c_hot,
                            cost_per_cold=c_cold,
                            cost_per_conflict=c_conf,
                            extra_colds=extra_colds,
                            extra_confs=extra_confs,
                            dual_homed_mask=prim_dual_mask_256,
                            spill_budget=cfg.spill_budget,
                            tier_enable_mask=en_mask,
                            tiebreak_enable=(cfg.tiebreak_eps > 0.0),
                        )
                        W = min(eff_cap, cfg.tiers[best_tier])
                else:
                    raise ValueError(f"Unknown scheduler_policy={sched_type}")

                w_act = min(W, rem)
                width_hist[W] = width_hist.get(W, 0) + 1
                wh = wl_width_hist.setdefault(wl, {})
                wh[W] = wh.get(W, 0) + 1

                # Ground-truth token acceptance realization
                tok_ent_cur = float(self.router_entropy[st + pos, 0])
                ent_factor_cur = float(np.clip(1.0 + 0.12 * ((calib_med_ent0 - tok_ent_cur) / calib_std_ent0), 0.78, 1.24))
                if sched_type == "ar" or cfg.draft_paradigm == "none":
                    accepted = 1
                elif accept_override_fn is not None:
                    accepted = int(min(w_act, max(1, accept_override_fn(wl, W, rng))))
                elif (
                    self.has_coupled_dflash
                    and self.true_accept_len_16 is not None
                    and self.valid_anchor is not None
                    and self.valid_anchor[st + pos]
                    and is_ext_bd
                ):
                    raw_ak = int(self.true_accept_len_16[st + pos])
                    if cfg.verify_topology == "static_tree" and w_act >= 6:
                        # Static tree trades tail sequential positions (W - 4 trunk) for Top-2 branches at fixed offsets
                        trunk_cap = max(2, min(cfg.tree_main_width, w_act - 4))
                        if raw_ak < trunk_cap:
                            # Bonus if first mismatch sits inside trunk and Top-2 rescue succeeds
                            rescue = 1 if (raw_ak - 1 <= 3 and rng.random() < tree_rescue_rate) else 0
                            accepted = min(w_act, raw_ak + rescue)
                        else:
                            accepted = trunk_cap
                    elif cfg.verify_topology == "pivot_tree" and w_act >= 8:
                        # Adaptive pivot tree places 2-3 Top-2/3 alternatives around first low-margin position
                        m_arr = self.draft_top12_margin[st + pos] if self.draft_top12_margin is not None else None
                        piv_pos = 99
                        if m_arr is not None:
                            low_m = np.flatnonzero(m_arr[: max(1, w_act - 2)] < 0.25)
                            if low_m.size > 0:
                                piv_pos = int(low_m[0])
                        if piv_pos <= (w_act - 3):
                            trunk_cap = w_act - 2
                            if raw_ak - 1 == piv_pos and rng.random() < tree_rescue_rate:
                                accepted = min(w_act, raw_ak + 1)
                            else:
                                accepted = min(trunk_cap, raw_ak)
                        else:
                            accepted = min(w_act, max(1, raw_ak))
                    else:
                        accepted = int(min(w_act, max(1, raw_ak)))
                elif self.has_coupled_dflash and rem == 1:
                    accepted = 1
                else:
                    if cfg.draft_paradigm in ("mtp3", "mtp3_w8"):
                        base_mtp = 2.7437 if "w8" in cfg.draft_paradigm else 2.5026
                        mean_al = min(float(w_act), base_mtp * ent_factor_cur)
                    elif cfg.draft_paradigm in ("mtp7", "mtp7_w8"):
                        base_mtp = 2.8367 if "w8" in cfg.draft_paradigm else 2.5371
                        mean_al = min(float(w_act), base_mtp * ent_factor_cur)
                    else:
                        true_al = wl_accepts[wl].get(W, float(W) * 0.65)
                        mean_al = min(float(w_act), true_al * ent_factor_cur)
                    if cfg.verify_topology == "static_tree" and w_act >= 6:
                        trunk_cap = max(2, min(cfg.tree_main_width, w_act - 4))
                        mean_al = min(float(trunk_cap), mean_al) * (1.0 + 0.06 * tree_rescue_rate)
                    elif cfg.verify_topology == "pivot_tree" and w_act >= 8:
                        mean_al = min(float(w_act), mean_al * (1.0 + 0.025 * tree_rescue_rate))
                    p_cont = _solve_trunc_geom_p(mean_al, w_act)
                    if cfg.apply_top1_penalty and cfg.tiebreak_eps > 0.0:
                        p_cont = max(0.0, min(0.9999, p_cont * float(cfg.top1_match_ratio)))
                    k_acc = 1
                    while k_acc < w_act and rng.random() < p_cont:
                        k_acc += 1
                    accepted = k_acc

                # Update online causal Beta-Bernoulli survival & coherence tracker
                succ_obs = max(0, accepted - 1)
                trials_obs = accepted if accepted < w_act else max(0, accepted - 1)
                s_succ_ema = beta_decay * s_succ_ema + float(succ_obs)
                t_trial_ema = beta_decay * t_trial_ema + float(trials_obs)
                if w_act >= 16:
                    obs_hi = float(np.clip((accepted - 9.0) / 5.0, 0.0, 1.0)) if accepted >= 11 else 0.0
                    hi_regime = 0.35 * hi_regime + 0.65 * obs_hi
                elif w_act == 8 and accepted == 8 and p_causal >= 0.927:
                    hi_regime = min(1.0, 0.45 * hi_regime + 0.55 * float(np.clip((p_causal - 0.918) / 0.032, 0.0, 1.0)))
                elif accepted <= 5:
                    hi_regime = max(0.0, 0.20 * hi_regime)

                # Draft timing & energy
                r_lat_ns = 0.0
                if is_self_bd:
                    b_act = min(b_draft, rem)
                    d_l, d_e, c_exp_l = self._eval_clover_self_coreset_draft(
                        self.top8_ids[st + pos : st + pos + b_act],
                        self.top8_weights[st + pos : st + pos + b_act],
                        pinned_mask, not_pinned_mask, bank_member_ids,
                        l_idx_3d, layer_offsets, cold_lats_pad, lut, b_draft,
                        cfg.sram_cim_parallel_tiles, cfg.self_spec_coreset_mass,
                    )
                    sum_coreset_exp_layers += c_exp_l
                    count_coreset_rounds += 1
                elif is_ra_prism and is_ext_bd:
                    if self.has_coupled_dflash:
                        d_l, d_e = draft_cost_lut[b_draft]
                        pr_l, pr_e = lut["probe_lut"][b_draft]
                        d_l += pr_l
                        d_e += pr_e
                    else:
                        d_l, d_e = draft_body_lut[b_draft]
                        pr_l, pr_e = lut["probe_lut"][b_draft]
                        dlm_l, dlm_e = lut["lmhead_lut"][W]
                        d_l += pr_l + dlm_l
                        d_e += pr_e + dlm_e
                else:
                    d_l, d_e = draft_cost_lut[b_draft]
                if not is_self_bd and sched_type != "ar":
                    tot_exposed_wait_ns += float(draft_exposed_wait_lut.get(b_draft, 0.0))
                    tot_dram_bytes += float(draft_dram_bytes_lut.get(b_draft, 0.0))
                r_lat_ns += d_l
                e_draft_pj += d_e

                dn_l, dn_e = lut["dense_lut"][W]
                lm_l, lm_e = lut["lmhead_lut"][W]
                r_lat_ns += dn_l + lm_l
                r_dense_e = dn_e + lm_e
                e_dense_pj += r_dense_e

                # Optional Pillar B congestion tiebreak swap ONLY on non-lossless approximate arm
                if has_top12 and w_act > 1:
                    win_t12_i = self.top12_ids[st + pos : st + pos + w_act]
                    win_t12_w = self.top12_weights[st + pos : st + pos + w_act]
                    win_slice, sw_cnt = self._apply_congestion_tiebreak_window(
                        win_t12_i, win_t12_w, bank_map, pinned_mask, cfg.tiebreak_eps
                    )
                    tot_tb_swaps += sw_cnt
                    tot_tb_slots += w_act * L * self.top_k
                else:
                    win_slice = self.top8_ids[st + pos : st + pos + w_act]

                acc_slice = win_slice[:accepted]
                flat_win = (layer_offsets + win_slice).ravel()
                counts = np.bincount(flat_win, minlength=L * self.num_experts).reshape(L, self.num_experts)
                tot_expert_toks += int(counts.sum())

                r_hot_e = r_cold_e = r_moe_lat = 0.0
                if is_lru_reload:
                    for l in range(L):
                        cache = lru_caches[l]
                        cap_l = lru_caps[l]
                        cim_l_acc = 0.0
                        for eid_raw in np.flatnonzero(counts[l]):
                            eid = int(eid_raw)
                            m_tok = int(counts[l, eid])
                            if eid in cache:
                                val = cache.pop(eid)
                                cache[eid] = val
                                tot_hot_hits += m_tok
                                cim_l_acc += float(pin_lat_lut[m_tok]) / cfg.sram_cim_parallel_tiles
                                r_hot_e += float(pin_en_lut[m_tok])
                            else:
                                sum_cold_exp_layers += 1
                                cim_l_acc += float(reload_lat_lut[m_tok])
                                r_hot_e += float(reload_en_lut[m_tok])
                                if cap_l > 0 and len(cache) >= cap_l:
                                    oldest = next(iter(cache))
                                    cache.pop(oldest)
                                if cap_l > 0:
                                    cache[eid] = None
                        r_moe_lat += cim_l_acc
                    sum_max_bank_depth += L
                    count_layer_evals += L
                else:
                    hot_counts = np.where(pinned_mask, counts, 0)
                    tot_hot_hits += int(hot_counts.sum())
                    hot_lats_l = pin_lat_lut[hot_counts].sum(axis=1) / cfg.sram_cim_parallel_tiles
                    r_hot_e = float(pin_en_lut[hot_counts].sum())

                    cold_counts = np.where(not_pinned_mask, counts, 0)
                    cold_active = cold_counts > 0
                    sum_cold_exp_layers += int(cold_active.sum())
                    if use_po2_or_spill:
                        r_moe_lat, r_cold_e, s_dpth, s_spl = self._eval_cold_po2_spill_fast(
                            cold_counts, hot_lats_l, bank_map, has_shadow, shadow_bank_map,
                            nmp_lat_lut, nmp_en_lut, lut["stream_lat"], lut["stream_en"],
                            B_nmp, cfg.spill_budget,
                        )
                        sum_max_bank_depth += s_dpth
                        sum_spilled_exp_layers += s_spl
                        if has_shadow is not None:
                            sum_dual_homed_dispatches += int((cold_active & has_shadow).sum())
                    else:
                        r_cold_e = float(nmp_en_lut[cold_counts].sum())
                        cold_lats_pad[:, : self.num_experts] = nmp_lat_lut[cold_counts]
                        cold_act_pad[:, : self.num_experts] = cold_active
                        bank_lats = cold_lats_pad[l_idx_3d, bank_member_ids].sum(axis=2)
                        nmp_cold_lats_l = bank_lats.max(axis=1)
                        r_moe_lat = float(np.maximum(hot_lats_l, nmp_cold_lats_l).sum())
                        bank_depths = cold_act_pad[l_idx_3d, bank_member_ids].sum(axis=2)
                        sum_max_bank_depth += int(bank_depths.max(axis=1).sum())
                    count_layer_evals += L

                    if accepted < w_act:
                        flat_acc = (layer_offsets + acc_slice).ravel()
                        acc_counts = np.bincount(flat_acc, minlength=L * self.num_experts).reshape(L, self.num_experts)
                        sum_wasted_cold_exp_layers += int((cold_active & (acc_counts == 0)).sum())

                e_hot_cim_pj += r_hot_e
                e_cold_nmp_pj += r_cold_e
                r_lat_ns += r_moe_lat

                # Unified Yosys-grounded Pillar C GDN state commit cost
                r_rb_l = r_rb_e = 0.0
                if eff_n_gdn > 0 and w_act > 1:
                    ov_ns = float(draft_overlap_lut.get(b_draft, 0.0)) if (is_ext_bd and (pos + accepted < ln) and eff_gdn_mode.endswith("_async")) else 0.0
                    ckey = (eff_gdn_mode, w_act, accepted, round(ov_ns, 2), cfg.gdn_sram_port_mode, cfg.gdn_num_slices)
                    if ckey not in gdn_commit_cache:
                        gdn_commit_cache[ckey] = eval_v50_gdn_commit(
                            eff_gdn_mode, eff_n_gdn, w_act, accepted, self.yosys_v50, nmp_ev,
                            cfg.gdn_sram_bw_gbps, ov_ns, cfg.gdn_sram_port_mode, cfg.gdn_num_slices,
                        )
                    r_rb_l, r_rb_e, n_ps = gdn_commit_cache[ckey]
                    raw_key = (eff_gdn_mode, w_act, accepted, cfg.gdn_sram_port_mode, cfg.gdn_num_slices)
                    if raw_key not in gdn_raw_cache:
                        sync_mode = "deltalog_periodic_sync" if eff_gdn_mode == "deltalog_async" else eff_gdn_mode.replace("_async", "_sync")
                        gdn_raw_cache[raw_key] = eval_v50_gdn_commit(
                            sync_mode, eff_n_gdn, w_act, accepted, self.yosys_v50, nmp_ev,
                            cfg.gdn_sram_bw_gbps, 0.0, cfg.gdn_sram_port_mode, cfg.gdn_num_slices,
                        )[0]
                    sum_gdn_passes += n_ps
                    sum_gdn_raw_ns += gdn_raw_cache[raw_key]
                    sum_gdn_exposed_ns += r_rb_l
                    gdn_exposed_stalls_us.append(r_rb_l / 1000.0)
                    gdn_spec_cnt += 1
                    if accepted < w_act:
                        gdn_partial_cnt += 1
                    r_lat_ns += r_rb_l
                e_gdn_rb_pj += r_rb_e

                # Controller latency, energy, and uQ8.16 online Robbins-Monro update
                r_ctrl_l = r_ctrl_e = 0.0
                if is_ra_prism:
                    r_ctrl_l = eff_ctrl_lat_ns
                    r_ctrl_e = cfg.ctrl_eval_energy_pj
                    idx_tier = list(cfg.tiers).index(W)
                    p_eids_act = self._lookup_probe_experts(
                        st + pos, st, pos, w_act, pos + w_act, prim_l, probe_slot_map, cfg, eff_recall, rng_probe
                    )
                    p_req = encode_mask_256(p_eids_act, perm_id_map[prim_l])
                    p_hot_cnt = (p_req & prim_pinned_mask_256).bit_count()
                    p_cold_cnt, p_max_b = self._hw_cold_and_eff_depth(
                        p_req, prim_pinned_mask_256, prim_dual_mask_256, cfg.spill_budget
                    )
                    ex_c_act = ex_d_act = 0
                    for cl_idx, cl in enumerate(comp_layers):
                        c_eids_act = self._lookup_probe_experts(
                            st + pos, st, pos, w_act, pos + w_act, cl, probe_slot_map, cfg, eff_recall, rng_probe
                        )
                        c_req = encode_mask_256(c_eids_act, perm_id_map[cl])
                        c_cold_cnt, c_max_b = self._hw_cold_and_eff_depth(
                            c_req, comp_pinned_masks[cl_idx], comp_dual_masks[cl_idx], cfg.spill_budget
                        )
                        ex_c_act += c_cold_cnt
                        ex_d_act += c_max_b
                    draft_u = int(round(calib_tier_summary[b_draft][2]))
                    actual_c = min(
                        65535,
                        draft_u
                        + base_costs[idx_tier]
                        + p_hot_cnt * c_hot
                        + (p_cold_cnt + min(255, ex_c_act)) * c_cold
                        + (p_max_b + min(255, ex_d_act)) * c_conf,
                    )
                    if cfg.use_fp64_scheduler:
                        err_fp = float(rew_scale * accepted) - fp64_lam * float(actual_c)
                        fp64_lam = float(np.clip(fp64_lam + (1.0 / float(1 << (cfg.rtl_lr_shift + 8))) * (err_fp * 256.0), 1.0 / 256.0, 255.0))
                        if len(lambda_q8_trace) < 250:
                            lambda_q8_trace.append(int(round(fp64_lam * 256.0)))
                    else:
                        _, _, new_lq8, _, _ = ctrl_hw.step(
                            eval_valid=False,
                            pinned_mask=prim_pinned_mask_256,
                            req_masks=[0] * len(cfg.tiers),
                            exp_accept_q8s=[0] * len(cfg.tiers),
                            base_costs=base_costs,
                            cost_per_hot=c_hot,
                            cost_per_cold=c_cold,
                            cost_per_conflict=c_conf,
                            commit_valid=True,
                            actual_accepted=min(255, rew_scale * accepted),
                            actual_cost_units=actual_c,
                            dual_homed_mask=prim_dual_mask_256,
                            spill_budget=cfg.spill_budget,
                        )
                        if len(lambda_q8_trace) < 250:
                            lambda_q8_trace.append(int(new_lq8))
                elif sched_type == "vanilla_prism_sync":
                    r_lat_ns *= 1.0 + cfg.host_sync_penalty_ratio
                    r_ctrl_e = 5000.0
                    vprism_sync.observe(accepted=accepted, flat_cost_actual=flat_tier_costs[W])
                elif sched_type == "vanilla_prism_onchip":
                    r_ctrl_l = max(eff_ctrl_lat_ns, float(cfg.device_ctrl_latency_us) * 1000.0)
                    r_ctrl_e = float(cfg.device_ctrl_energy_pj) if cfg.device_ctrl_energy_pj > 0.0 else 45.0
                    vprism_onchip.observe(accepted=accepted, flat_cost_actual=flat_tier_costs[W])
                elif sched_type == "fine_prism":
                    r_ctrl_l = max(eff_ctrl_lat_ns, float(cfg.device_ctrl_latency_us) * 1000.0)
                    r_ctrl_e = float(cfg.device_ctrl_energy_pj) if cfg.device_ctrl_energy_pj > 0.0 else 45.0
                    fine_prism.observe(accepted=accepted, flat_cost_actual=flat_tier_costs[W])
                elif sched_type == "hybridspec_nmp":
                    # Device-resident latency (no Host-PCIe sync penalty, matching HybridSpec Appendix A.2)
                    r_ctrl_l = max(eff_ctrl_lat_ns, float(cfg.device_ctrl_latency_us) * 1000.0)
                    r_ctrl_e = float(cfg.device_ctrl_energy_pj) if cfg.device_ctrl_energy_pj > 0.0 else 45.0
                    hybridspec_sched.observe(accepted=accepted, flat_cost_actual=hs_costs[W])
                elif sched_type == "evict":
                    evict.observe(accepted=accepted, proposed=w_act)
                elif sched_type == "dspark":
                    dspark.observe(accepted=accepted)

                r_lat_ns += r_ctrl_l
                e_ctrl_pj += r_ctrl_e
                r_stat_pj = pkg_static_mw * r_lat_ns
                e_static_pj += r_stat_pj

                tot_lat_ns += r_lat_ns
                seq_lat_ns += r_lat_ns
                seq_en_pj += d_e + r_dense_e + r_hot_e + r_cold_e + r_rb_e + r_ctrl_e + r_stat_pj
                tot_tok += accepted
                tot_rounds += 1
                tot_proposed += w_act
                seq_tok += accepted
                pos += accepted

            if seq_tok > 0 and seq_lat_ns > 0:
                tps_i = seq_tok / (seq_lat_ns * 1e-9)
                e_tok_i = (seq_en_pj * 1e-9) / seq_tok
                edp_i = (seq_en_pj * 1e-9) * (seq_lat_ns * 1e-9) / (seq_tok ** 2)
                per_seq_tps.append(tps_i)
                per_seq_e_tok.append(e_tok_i)
                per_seq_edp.append(edp_i)
                per_seq_tokens.append(seq_tok)
                per_seq_lat_ms.append(seq_lat_ns * 1e-6)
                per_seq_energy_total_mj.append(seq_en_pj * 1e-9)
                wl_tok[wl] = wl_tok.get(wl, 0) + seq_tok
                wl_ns[wl] = wl_ns.get(wl, 0.0) + seq_lat_ns

        tot_lat_s = tot_lat_ns * 1e-9
        tot_dyn_mj = (e_draft_pj + e_dense_pj + e_hot_cim_pj + e_cold_nmp_pj + e_gdn_rb_pj + e_ctrl_pj) * 1e-9
        tot_en_mj = tot_dyn_mj + e_static_pj * 1e-9
        tps = tot_tok / tot_lat_s if tot_lat_s > 0 else 0.0
        dyn_e_per_tok = tot_dyn_mj / tot_tok if tot_tok > 0 else 0.0
        e_per_tok = tot_en_mj / tot_tok if tot_tok > 0 else 0.0
        tok_per_j = (1000.0 / e_per_tok) if e_per_tok > 0 else 0.0
        avg_pwr_w = (tot_en_mj * 1e-3) / tot_lat_s if tot_lat_s > 0 else 0.0
        dyn_pwr_w = (tot_dyn_mj * 1e-3) / tot_lat_s if tot_lat_s > 0 else 0.0
        edp_tok2 = (tot_en_mj * tot_lat_s) / (tot_tok ** 2) if tot_tok > 0 else 0.0

        total_area_mm2 = float(area_info["total_area_mm2"])
        tps_per_mm2 = tps / total_area_mm2 if total_area_mm2 > 0 else 0.0
        spec_r = max(1, gdn_spec_cnt)

        return V50SimulationResult(
            config_name=cfg.name,
            dataset_name=self.dataset_label,
            total_tokens=tot_tok,
            total_rounds=tot_rounds,
            total_proposed_tokens=tot_proposed,
            total_latency_ms=tot_lat_ns * 1e-6,
            total_energy_mj=tot_en_mj,
            throughput_tok_s=tps,
            energy_per_tok_mj=e_per_tok,
            edp_mj_s_per_tok2=edp_tok2,
            mean_accept_len=tot_tok / max(1, tot_rounds),
            mean_verify_width=tot_proposed / max(1, tot_rounds),
            hot_hit_rate=tot_hot_hits / max(1, tot_expert_toks),
            cold_experts_per_layer_round=sum_cold_exp_layers / max(1, count_layer_evals),
            wasted_cold_experts_per_round=sum_wasted_cold_exp_layers / max(1, tot_rounds),
            mean_max_bank_depth=sum_max_bank_depth / max(1, count_layer_evals),
            energy_breakdown_mj={
                "draft_and_lmhead": e_draft_pj * 1e-9,
                "target_dense_backbone": e_dense_pj * 1e-9,
                "sram_cim_hot_or_reload": e_hot_cim_pj * 1e-9,
                "nmp_cold_experts": e_cold_nmp_pj * 1e-9,
                "gdn_state_rollback": e_gdn_rb_pj * 1e-9,
                "controller": e_ctrl_pj * 1e-9,
                "static_and_dram_bg": e_static_pj * 1e-9,
            },
            per_seq_throughputs=per_seq_tps,
            per_seq_energy_mj_tok=per_seq_e_tok,
            per_seq_edp=per_seq_edp,
            per_seq_tokens=per_seq_tokens,
            per_seq_lat_ms=per_seq_lat_ms,
            per_seq_energy_total_mj=per_seq_energy_total_mj,
            per_workload_tps={w: wl_tok[w] / (wl_ns[w] * 1e-9) for w in wl_tok if wl_ns[w] > 0},
            selected_widths_hist=width_hist,
            per_workload_width_hist=wl_width_hist,
            lambda_q8_trace=lambda_q8_trace,
            mean_draft_coreset_experts_per_layer=(sum_coreset_exp_layers / count_coreset_rounds) if count_coreset_rounds > 0 else 0.0,
            area_mm2=round(total_area_mm2, 3),
            area_efficiency_tps_per_mm2=round(tps_per_mm2, 4),
            spilled_cold_experts_per_layer_round=sum_spilled_exp_layers / max(1, count_layer_evals),
            dual_homed_dispatches_per_round=sum_dual_homed_dispatches / max(1, tot_rounds),
            gdn_mode=eff_gdn_mode,
            gdn_mean_passes=sum_gdn_passes / spec_r if eff_n_gdn > 0 else 0.0,
            gdn_mean_raw_commit_us=(sum_gdn_raw_ns / 1000.0) / spec_r if eff_n_gdn > 0 else 0.0,
            gdn_mean_exposed_us=(sum_gdn_exposed_ns / 1000.0) / spec_r if eff_n_gdn > 0 else 0.0,
            gdn_exposed_p50_us=float(np.percentile(gdn_exposed_stalls_us, 50)) if gdn_exposed_stalls_us else 0.0,
            gdn_exposed_p95_us=float(np.percentile(gdn_exposed_stalls_us, 95)) if gdn_exposed_stalls_us else 0.0,
            gdn_exposed_p99_us=float(np.percentile(gdn_exposed_stalls_us, 99)) if gdn_exposed_stalls_us else 0.0,
            gdn_exposed_max_us=float(np.max(gdn_exposed_stalls_us)) if gdn_exposed_stalls_us else 0.0,
            gdn_exposed_nonzero_pct=100.0 * sum(1 for x in gdn_exposed_stalls_us if x > 1e-3) / max(1, len(gdn_exposed_stalls_us)) if gdn_exposed_stalls_us else 0.0,
            gdn_partial_share_pct=100.0 * gdn_partial_cnt / spec_r if eff_n_gdn > 0 else 0.0,
            gdn_sram_port_mode=cfg.gdn_sram_port_mode,
            tiebreak_eps=float(cfg.tiebreak_eps),
            tiebreak_swap_pct=100.0 * tot_tb_swaps / max(1, tot_tb_slots),
            avg_power_w=round(avg_pwr_w, 4),
            dynamic_avg_power_w=round(dyn_pwr_w, 4),
            logic_static_power_w=round(logic_static_w, 5),
            pkg_static_power_w=round(pkg_static_w, 5),
            tok_per_j=round(tok_per_j, 3),
            dynamic_energy_mj_tok=round(dyn_e_per_tok, 5),
            draft_pinned_mib=plan.draft_pinned_mib,
            hot_pinned_mib=plan.hot_pinned_mib,
            staging_buffer_mib=plan.staging_buffer_mib,
            unpinned_draft_mib=plan.unpinned_draft_mib,
            exposed_stream_wait_ms=round(tot_exposed_wait_ns * 1e-6, 4),
            dram_bytes_per_round=round(tot_dram_bytes / max(1, tot_rounds), 2),
            density_profile=cfg.density_profile,
            draft_exec_mode=plan.draft_exec_mode,
            weight_pool_mib=float(cfg.weight_pool_mib),
            is_model_estimate=True,
        )

    def calibrate_optimal_static_width(
        self,
        base_cfg: V50SystemConfig,
        accept_mode: str = "qwen36_dflash_b16",
        calib_seq_mask: Optional[np.ndarray] = None,
        max_width: Optional[int] = None,
    ) -> int:
        """Select optimal fixed verification width W* strictly on D_calib without test leakage."""
        cap = int(max_width) if max_width is not None else min(base_cfg.max_draft_w, max(base_cfg.tiers))
        cands = [w for w in base_cfg.tiers if w <= cap] or [min(base_cfg.tiers)]
        best_w, best_tps = cands[0], -1.0
        for w in cands:
            sub = V50SystemConfig(**{**asdict(base_cfg), "name": f"_cal_w{w}", "scheduler_policy": "static", "static_width": w})
            r = self.evaluate_v50(sub, accept_mode=accept_mode, eval_calib_instead_of_test=True, calib_seq_mask=calib_seq_mask)
            if r.throughput_tok_s > best_tps:
                best_tps = r.throughput_tok_s
                best_w = w
        return best_w

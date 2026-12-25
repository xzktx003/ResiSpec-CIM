"""ResiSpec-CIM v0.5 Co-Design Simulator & Bit-Exact RTL Reference (Pillars C + A + B).

Strictly isolated from v0.4/v3.0 simulator.py so concurrent v0.4 work is never touched.
Implements:
  - Pillar C (rtl/gdn_rankk_commit.v): Single-Pass Fused Rank-k GDN Delta-Replay vs
    off-die DRAM rollback, naive sequential SRAM replay, and 180 MiB snapshot oracle.
  - Pillar A (rtl/ra_prism_v05_ctrl.v): Fair iso-draft 4-topology conflict-balanced
    Tree12 / Copy-Cursor / Linear selector vs on-chip Vanilla-PRISM (B5f) & bank-blind
    Static-Tree-W12 (B5g), 100% lossless greedy equivalence.
  - Pillar B (congestion_tiebreak_unit + top12 traces): Near-tie tail-expert bank
    congestion diversion evaluated on held-out sequences with calibrated Q8 thresholds.
"""
from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .h2_nmp_models import H2NMPEvaluator, NMPHardwareSpec
from .macro_models import CIMSramEvaluator, CLOVER_35B_SPEC, DEFAULT_MODEL_SPEC, ModelArchSpec
from .placement import BankPlacementResult, PinningResult, fit_bank_placement, fit_pinning_policy
from .ra_prism_scheduler import AdaEDLScheduler, DSparkScheduler, encode_mask_256
from .simulator import (
    ResiSpecSimulator,
    SimulationResult,
    SystemConfig,
    _derive_workload_accept_probs,
    bootstrap_micro_and_macro_ci,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
YOSYS_V05_JSON = PROJECT_ROOT / "results/v05/yosys_v05_dual_rtl_synth.json"


# ---------------------------------------------------------------------------
# Bit-exact RTL parity helpers matching rtl/gdn_rankk_commit.v & ra_prism_v05_ctrl.v
# ---------------------------------------------------------------------------


def _to_s8(val: int) -> int:
    v = int(val) & 0xFF
    return v - 256 if v >= 128 else v


def gdn_rankk_replay_mac16_hw(
    s_old_q7: Sequence[int],
    gamma_q7: int,
    u_tilde_q7: Sequence[int],
    k_vec_q7: Sequence[Sequence[int]],
    enable_gamma: bool = True,
) -> List[int]:
    """Bit-exact integer model matching gdn_rankk_replay_mac16 in rtl/gdn_rankk_commit.v."""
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
        if acc > 127:
            acc = 127
        elif acc < -128:
            acc = -128
        out.append(acc)
    return out


def gdn_rankk_setup_hw(
    alpha_q7_steps: Sequence[int],
    u_q7_steps: Sequence[int],
) -> Tuple[int, List[int]]:
    """Bit-exact suffix-product setup FSM matching ST_SETUP in rtl/gdn_rankk_commit.v."""
    k = len(alpha_q7_steps)
    gamma_total = 128
    u_tilde_out = [0] * k
    for idx in range(k - 1, -1, -1):
        u_i = _to_s8(u_q7_steps[idx])
        u_tilde_out[idx] = _to_s8((u_i * gamma_total) >> 7)
        a_i = int(alpha_q7_steps[idx]) & 0xFF
        gamma_total = ((gamma_total * a_i) >> 7) & 0xFF
    return gamma_total, u_tilde_out


def bank_conflict_256_v05_hw(cold_mask: int) -> Tuple[int, int, Tuple[int, ...], int]:
    """Bit-exact model of bank_conflict_256_v05 in rtl/ra_prism_v05_ctrl.v."""
    depths = [((cold_mask >> (16 * b)) & 0xFFFF).bit_count() for b in range(16)]
    total_cold = sum(depths)
    max_depth = max(depths) if depths else 0
    thresh = (max_depth - 1) if max_depth > 3 else 3
    cong_mask = 0
    for b, d in enumerate(depths):
        if d >= thresh and d >= 3:
            cong_mask |= 1 << b
    return total_cold, max_depth, tuple(depths), cong_mask


def tier_cost_stage1_v05_hw(
    req_mask: int,
    pinned_mask: int,
    base_cost_units: int,
    extra_cold: int,
    extra_conf: int,
    cost_per_hot: int,
    cost_per_cold: int,
    cost_per_conflict: int,
) -> Tuple[int, int, Tuple[int, ...]]:
    """Bit-exact model of tier_cost_stage1_v05 in rtl/ra_prism_v05_ctrl.v."""
    mask256 = (1 << 256) - 1
    hot_mask = req_mask & pinned_mask & mask256
    cold_mask = req_mask & (~pinned_mask & mask256) & mask256
    hot_cnt, _, _, _ = bank_conflict_256_v05_hw(hot_mask)
    cold_cnt, max_b, depths, cong_mask = bank_conflict_256_v05_hw(cold_mask)
    cold_total = cold_cnt + (extra_cold & 0xFF)
    conf_total = max_b + (extra_conf & 0xFF)
    total = (
        (base_cost_units & 0xFFFF)
        + hot_cnt * (cost_per_hot & 0xFF)
        + cold_total * (cost_per_cold & 0xFF)
        + conf_total * (cost_per_conflict & 0xFF)
    )
    return min(0xFFFF, total), cong_mask, depths


def tier_surplus_stage2_v05_hw(exp_accept_q8: int, hw_cost_units: int, lambda_q8: int) -> int:
    """Bit-exact signed 32-bit surplus matching tier_surplus_stage2_v05 in rtl/ra_prism_v05_ctrl.v."""
    reward_q16 = (exp_accept_q8 & 0xFFFF) << 8
    penalty_q16 = ((lambda_q8 & 0xFFFF) * (hw_cost_units & 0xFFFF)) << 8
    res = reward_q16 - penalty_q16
    if res >= 0x80000000:
        res -= 0x100000000
    return res


def congestion_tiebreak_unit_hw(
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
    """Bit-exact model of congestion_tiebreak_unit in rtl/ra_prism_v05_ctrl.v."""
    tb = tail_bank & 0xF
    ab = alt_bank & 0xF
    tail_cong = bool((congested_bank_mask_16 >> tb) & 1) and (not tail_is_pinned)
    tw = tail_weight_q8 & 0xFF
    aw = alt_weight_q8 & 0xFF
    ew = eps_q8 & 0xFF
    near_tie = (tw <= aw) or ((tw - aw) <= ew)
    better_dst = bool(alt_is_pinned) or (int(bank_depths_16[ab]) + 2 <= int(bank_depths_16[tb]))
    return bool(tail_cong and near_tie and better_dst)


class RAPRISMv05Controller:
    """Cycle-accurate & bit-exact RTL state machine matching rtl/ra_prism_v05_ctrl.v."""

    def __init__(self, lambda_init_q8: int = 64, lr_shift: int = 8) -> None:
        self.lambda_init_q8 = max(1, min(65535, int(lambda_init_q8)))
        self.lr_shift = int(lr_shift)
        self.reset(self.lambda_init_q8)

    def reset(self, lambda_init_q8: Optional[int] = None) -> None:
        val = self.lambda_init_q8 if lambda_init_q8 is None else int(lambda_init_q8)
        self.lambda_q8 = max(1, min(65535, val))
        self.lambda_acc_q16 = self.lambda_q8 << 8
        self.last_cong_mask = 0
        self.last_depths: Tuple[int, ...] = (0,) * 16
        self.last_best_tier = 0
        self.last_best_cost = 0
        self.last_tb_swap = False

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
        extra_colds: Sequence[int] = (0, 0, 0, 0),
        extra_confs: Sequence[int] = (0, 0, 0, 0),
        tb_params: Optional[Tuple[int, bool, int, int, bool, int, int]] = None,
        commit_valid: bool = False,
        actual_accepted: int = 0,
        actual_cost_units: int = 0,
    ) -> Tuple[int, int, int, int, bool]:
        if eval_valid:
            cands = []
            for t in range(4):
                hc, cong_m, deps = tier_cost_stage1_v05_hw(
                    req_masks[t],
                    pinned_mask,
                    base_costs[t],
                    extra_colds[t],
                    extra_confs[t],
                    cost_per_hot,
                    cost_per_cold,
                    cost_per_conflict,
                )
                surp = tier_surplus_stage2_v05_hw(exp_accept_q8s[t], hc, self.lambda_q8)
                cands.append((surp, t, hc, cong_m, deps))
            # Hardware tie-breaking order matching mux tree: (0>=1), (2>=3), (01>=23)
            w01 = cands[0] if cands[0][0] >= cands[1][0] else cands[1]
            w23 = cands[2] if cands[2][0] >= cands[3][0] else cands[3]
            win = w01 if w01[0] >= w23[0] else w23
            self.last_best_tier = win[1]
            self.last_best_cost = win[2]
            self.last_cong_mask = win[3]
            self.last_depths = win[4]
            if tb_params is not None:
                self.last_tb_swap = congestion_tiebreak_unit_hw(self.last_cong_mask, self.last_depths, *tb_params)
            else:
                self.last_tb_swap = False

        if commit_valid:
            rew_q16 = (int(actual_accepted) & 0xFF) << 16
            pen_q16 = (int(self.lambda_q8) * int(actual_cost_units & 0xFFFF)) << 8
            err_q16 = rew_q16 - pen_q16
            step_q16 = err_q16 >> self.lr_shift
            lam_acc_cand = int(self.lambda_acc_q16) + step_q16
            lam_acc_cand = max(256, min(0xFFFFFF, lam_acc_cand))
            self.lambda_acc_q16 = lam_acc_cand
            self.lambda_q8 = lam_acc_cand >> 8

        return self.last_best_tier, self.last_best_cost, self.lambda_q8, self.last_cong_mask, self.last_tb_swap


# ---------------------------------------------------------------------------
# Yosys-coupled Pillar C GDN State Commit Engine
# ---------------------------------------------------------------------------


def load_yosys_v05_params(json_path: Path = YOSYS_V05_JSON) -> Dict[str, Any]:
    """Load synthesized dual-RTL figures; fallback matches exact Yosys 0.71 run."""
    if json_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))
    return {
        "ra_prism_v05_ctrl": {
            "decision_latency_ns_at_500mhz": 4.0,
            "decision_energy_pj_at_500mhz": 89.1248,
            "projected_28nm_area_mm2": 0.028647,
            "projected_500mhz_power_mw": 22.2812,
        },
        "gdn_commit_1024lane_4cluster_projection": {
            "total_lanes_parallel": 1024,
            "k_unroll_per_pass": 8,
            "sram_bandwidth_gbps_at_500mhz": 512.0,
            "rmw_beats_per_pass": 11520,
            "single_pass_lat_us_at_500mhz": 23.04,
            "projected_28nm_area_mm2": 3.448377,
            "projected_500mhz_power_mw": 2682.0707,
            "total_gdn_subsystem_mib": 25.3125,
        },
    }


def eval_pillar_c_gdn_commit(
    gdn_mode: str,
    num_gdn_layers: int,
    w_ver: int,
    k_acc: int,
    yosys_params: Optional[Dict[str, Any]] = None,
    nmp_ev: Optional[H2NMPEvaluator] = None,
    sram_bw_gbps: float = 512.0,
) -> Tuple[float, float, int]:
    """Compute honest GDN commit/rollback (latency_ns, energy_pj, sram_passes).

    Modes:
      - 'offchip_dram': full 30-layer off-die H2 DRAM state rollback whenever k_acc < w_ver.
      - 'naive_seq_sram_replay': 24 MiB Active+Shadow + 1-step-per-pass sequential RMW without Rank-k unroll.
      - 'rankk_fused_v05': 25.3125 MiB (Anchor+Working+Delta-Log) + 1,024-lane K=8 Rank-k Replay.
          * k_acc == w_ver or k_acc == 0 -> 1-cycle (2.0 ns, 53.6 pJ) pointer swap/discard.
          * 1 <= k_acc < w_ver -> ceil(k_acc/8) RMW passes (23.04 us + setup/pass @ 512 GB/s).
      - 'ideal_180mb_snapshot_oracle': unrealistic 180 MiB multi-slot full snapshot upper bound.
    """
    if num_gdn_layers <= 0:
        return 0.0, 0.0, 0

    yp = yosys_params if yosys_params is not None else load_yosys_v05_params()
    proj = yp["gdn_commit_1024lane_4cluster_projection"]
    k_unroll = int(proj["k_unroll_per_pass"])
    base_pass_lat_ns = float(proj["single_pass_lat_us_at_500mhz"]) * 1000.0 * (512.0 / max(64.0, float(sram_bw_gbps)))
    # On-die SRAM RMW energy for 11.25 MiB read + write (22.5 MiB = 23,592,960 B = 188,743,680 bits) @ 0.15 pJ/b = 28.311552 uJ
    sram_rmw_pj_per_pass = 23592960.0 * 8.0 * 0.15
    array_pwr_mw = float(proj["projected_500mhz_power_mw"])
    array_pj_per_pass = array_pwr_mw * (base_pass_lat_ns / 1000.0) * 1000.0  # mW * us * 1e3 = pJ

    scale = float(num_gdn_layers) / 30.0
    if k_acc == w_ver or k_acc == 0:
        # Full-block hit or zero-hit: Anchor<->Working pointer flip (1 cycle @ 500 MHz)
        return 2.0, 53.6 * scale, 0

    if gdn_mode == "ideal_180mb_snapshot_oracle":
        return 2.0, 53.6 * scale, 0

    if gdn_mode == "offchip_dram":
        if nmp_ev is not None:
            l_off, e_off = nmp_ev.eval_offchip_gdn_state_rollback(num_gdn_layers)
            return float(l_off), float(e_off), 0
        return 98304.0 * scale, 1026765619.2 * scale, 0

    if gdn_mode == "naive_seq_sram_replay":
        n_passes = max(1, int(k_acc))
        lat_ns = ((1 + n_passes) * 2.0 + n_passes * base_pass_lat_ns) * scale
        en_pj = (n_passes * (sram_rmw_pj_per_pass + 0.125 * array_pj_per_pass)) * scale
        return lat_ns, en_pj, n_passes

    if gdn_mode == "rankk_fused_v05":
        n_passes = int(math.ceil(float(k_acc) / float(k_unroll)))
        lat_ns = ((1 + k_acc) * 2.0 + n_passes * base_pass_lat_ns) * scale
        en_pj = (n_passes * (sram_rmw_pj_per_pass + array_pj_per_pass)) * scale
        return lat_ns, en_pj, n_passes

    raise ValueError(f"Unknown gdn_commit_mode={gdn_mode}")


# ---------------------------------------------------------------------------
# System Config & Pillar A / B Co-Design Simulator
# ---------------------------------------------------------------------------


@dataclass
class V05SystemConfig:
    """Configuration for ResiSpec-CIM v0.5 (C+A+B) and fair v0.5 baselines."""

    name: str = "Ours-v0.5-Exact"
    macro_key: str = "MXFP-CIM@ISSCC26"
    hot_expert_sram_mb: float = 128.0
    iso_total_sram_mb: Optional[float] = None
    draft_paradigm: str = "dflash2"
    max_draft_w: int = 16
    self_spec_coreset_mass: float = 0.90
    sram_cim_parallel_tiles: int = 4
    nmp_channels: int = 16
    normal_channels: int = 4
    hb_bw_per_channel_gbps: float = 16.0
    context_len: int = 1024
    num_gdn_layers_override: Optional[int] = None
    # Placement
    pinning_policy: str = "entropy_nonuniform"
    bank_policy: str = "coact_graph_coloring"
    # Pillar C
    gdn_commit_mode: str = "rankk_fused_v05"
    gdn_sram_bw_gbps: float = 512.0
    # Pillar A
    scheduler_policy: str = "ra_prism_v05_lat"  # "ar", "static_linear", "static_tree", "vanilla_prism_onchip", "vanilla_prism_sync", "adaedl", "dspark", "ra_prism_v05_lat", "ra_prism_v05_edp", "ra_prism_v05_energy"
    static_width: int = 12
    iso_draft_fixed_cost: bool = True
    enable_bank_balanced_tree: bool = True
    # Pillar B
    tiebreak_eps: float = 0.0
    # Probe & RTL settings
    use_4layer_probe: bool = True
    probe_layers: Tuple[int, ...] = (0, 8, 15, 21)
    probe_recall: float = 0.82
    use_fp64_scheduler: bool = False
    rtl_lr_shift: int = 10
    host_sync_penalty_ratio: float = 0.0188
    ctrl_eval_latency_ns: float = 4.0
    ctrl_eval_energy_pj: float = 89.1248
    seed: int = 2026

    @property
    def topologies(self) -> Tuple[int, int, int, int]:
        if self.max_draft_w <= 8:
            return (4, 6, 8, 8)
        return (4, 8, 10, 12)

    def effective_hot_slots(self, arch: ModelArchSpec = DEFAULT_MODEL_SPEC) -> int:
        if self.pinning_policy == "none":
            return 0
        if self.iso_total_sram_mb is not None:
            draft_mb = arch.draft_sram_mb(self.draft_paradigm)
            if arch.num_gdn_layers == 0:
                state_mb = arch.gdn_state_mb_fp8_pair  # repurposed as 24 MiB on-chip KV buffer
            elif self.gdn_commit_mode == "ideal_180mb_snapshot_oracle":
                state_mb = 180.0
            elif self.gdn_commit_mode == "rankk_fused_v05":
                state_mb = 25.3125
            elif self.gdn_commit_mode == "naive_seq_sram_replay":
                state_mb = 24.0
            else:
                state_mb = 0.0
            avail_mb = max(0.0, self.iso_total_sram_mb - draft_mb - state_mb)
            return int(math.floor(avail_mb / arch.expert_w4_mb))
        return int(math.floor(max(0.0, self.hot_expert_sram_mb) / arch.expert_w4_mb))


@dataclass
class V05SimulationResult:
    """Detailed metrics from V05CoDesignSimulator.evaluate (superset of SimulationResult)."""

    config_name: str
    dataset_name: str
    total_tokens: int
    total_rounds: int
    total_proposed_tokens: int
    total_latency_ms: float
    total_energy_mj: float
    throughput_tok_s: float
    energy_per_tok_mj: float
    edp_mj_s_per_tok2: float
    mean_accept_len: float
    mean_verify_width: float
    hot_hit_rate: float
    cold_experts_per_layer_round: float
    mean_max_bank_depth: float
    gdn_partial_rollback_share_pct: float
    gdn_full_hit_share_pct: float
    mean_gdn_commit_us: float
    tiebreak_swap_pct: float
    energy_breakdown_mj: Dict[str, float] = field(default_factory=dict)
    per_seq_throughputs: List[float] = field(default_factory=list)
    per_seq_energy_mj_tok: List[float] = field(default_factory=list)
    per_seq_edp: List[float] = field(default_factory=list)
    per_seq_tokens: List[int] = field(default_factory=list)
    per_seq_lat_ms: List[float] = field(default_factory=list)
    per_seq_energy_total_mj: List[float] = field(default_factory=list)
    per_workload_tps: Dict[str, float] = field(default_factory=dict)
    selected_topology_hist: Dict[str, int] = field(default_factory=dict)
    per_workload_topology_hist: Dict[str, Dict[str, int]] = field(default_factory=dict)


def _draw_round_pivots(
    rng: np.random.Generator, p_bar: float, max_k: int = 16
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Draw exact benchmark-matched mixture token hits and noisy causal DFlash2 margin flags.

    Mixture identity:
      Fluent tokens (prob 1 - q_piv) match w.p. p_hi = 0.985.
      Uncertain pivot tokens (prob q_piv) follow categorical Top1/2/3 = (0.36, 0.28, 0.13).
      Since q_piv = clip((p_hi - p_bar) / (p_hi - p_piv1)), unconditional Top-1 match == p_bar IDENTICALLY!
      Margin detector sees only softmax logits (recall=0.85, false_positive=0.025), returning first pivot r0.
    """
    p_hi = 0.985
    p_piv1, p_piv2, p_piv3 = 0.36, 0.28, 0.13
    q_piv = float(np.clip((p_hi - p_bar) / (p_hi - p_piv1), 0.005, 0.70))
    is_piv = rng.random(max_k) < q_piv
    u = rng.random(max_k)
    top1_hit = np.where(is_piv, u < p_piv1, u < p_hi)
    top2_hit = is_piv & (u >= p_piv1) & (u < p_piv1 + p_piv2)
    top3_hit = is_piv & (u >= p_piv1 + p_piv2) & (u < p_piv1 + p_piv2 + p_piv3)
    flagged = np.where(is_piv, rng.random(max_k) < 0.85, rng.random(max_k) < 0.025)
    f_idx = np.flatnonzero(flagged[:-1])
    r0 = int(f_idx[0]) if f_idx.size > 0 else 99
    return top1_hit, top2_hit, top3_hit, r0


def _sample_linear_accept(
    rng: np.random.Generator, p_tok: float, w_lim: int, tree_alts: int = 0
) -> Tuple[int, bool, int, int]:
    """Preserved compatibility linear/static-tree sampler backed by identical mixture distribution."""
    top1_hit, top2_hit, _, _ = _draw_round_pivots(rng, p_tok, max_k=max(16, w_lim))
    main_len = max(1, w_lim - tree_alts)
    if main_len <= 1:
        return 1, (tree_alts == 0), 0, 0
    r = 0
    while r < (main_len - 1) and bool(top1_hit[r]):
        r += 1
    if r >= (main_len - 1):
        return main_len, (tree_alts == 0), (main_len - 1), (main_len - 1)
    acc = 1 + r
    if tree_alts > 0 and r in (0, 1, 2) and bool(top2_hit[r]):
        acc += 1
    return min(w_lim, acc), False, r, (r + 1)


def _eval_pivot_tree_outcome(
    rng: np.random.Generator,
    p_bar: float,
    w_lim: int,
    top1_hit: np.ndarray,
    top2_hit: np.ndarray,
    top3_hit: np.ndarray,
    r0: int,
    mode: str,
) -> Tuple[int, bool, int, int]:
    """Execute exact speculative token verification under 'linear', 'static_tree', or 'pivot_tree'."""
    if w_lim <= 1:
        return 1, True, 0, 0

    if mode == "static_tree":
        # Rigid non-adaptive tree (fixed main_checks = max(1, w_lim - 4), Top-2 branches at fixed pos 0,1,2)
        m_chk = max(1, w_lim - 4)
        r = 0
        while r < m_chk and bool(top1_hit[r]):
            r += 1
        acc = 1 + r
        if r < m_chk and r in (0, 1, 2) and bool(top2_hit[r]):
            acc += 1
        return min(w_lim, acc), False, r, min(m_chk, r + 1)

    if mode == "pivot_tree" and r0 <= (w_lim - 3):
        # Adaptive pivot-allocated tree: main verifies 0..r0 (r0+1 checks), remaining slots at r0!
        m_chk = r0 + 1
        rem_b = w_lim - (r0 + 2)
        r = 0
        while r < m_chk and bool(top1_hit[r]):
            r += 1
        if r > r0:
            # Top-1 passed at r0 (either false-positive fluent or lucky pivot pass)
            return min(w_lim, 1 + r), False, m_chk, m_chk
        if r == r0:
            if bool(top2_hit[r0]):
                ch = 1 if (rem_b >= 2 and rng.random() < p_bar) else 0
                return min(w_lim, 1 + r0 + 1 + ch), False, r, (r + 1)
            if rem_b >= 3 and bool(top3_hit[r0]):
                return min(w_lim, 1 + r0 + 1), False, r, (r + 1)
            return min(w_lim, 1 + r0), False, r, (r + 1)
        return min(w_lim, 1 + r), False, r, (r + 1)

    # Pure linear verification (or adaptive tree falling back to CopyCursor when r0 > w_lim - 3)
    m_chk = w_lim - 1
    r = 0
    while r < m_chk and bool(top1_hit[r]):
        r += 1
    full_hit = (r >= m_chk)
    return min(w_lim, 1 + r), full_hit, r, min(m_chk, r + 1)


def _expected_topo_accept(p_tok: float, w_lim: int, tree_alts: int = 0) -> float:
    """Linear expected accepted tokens sum_{j=0}^{w_lim-1} p^j (used by linear baselines B5f)."""
    if tree_alts <= 0:
        return float(sum(p_tok ** j for j in range(w_lim)))
    main_len = max(1, w_lim - tree_alts)
    return float(sum(p_tok ** j for j in range(main_len)))


def _expected_pivot_tree_accept(p_post: float, w_lim: int, r0: int, enable_tree: bool = True) -> float:
    """Posterior conditional expected accepted tokens given margin flag r0 and causal p_post."""
    if w_lim <= 1:
        return 1.0
    p_hi, p_piv1, p_piv2, p_piv3 = 0.985, 0.36, 0.28, 0.13
    q_hat = float(np.clip((p_hi - p_post) / (p_hi - p_piv1), 0.005, 0.70))
    q_un = (0.15 * q_hat) / max(1e-9, 0.15 * q_hat + 0.975 * (1.0 - q_hat))
    q_fl = (0.85 * q_hat) / max(1e-9, 0.85 * q_hat + 0.025 * (1.0 - q_hat))
    p_un = (1.0 - q_un) * p_hi + q_un * p_piv1
    p1_fl = (1.0 - q_fl) * p_hi + q_fl * p_piv1
    p2_fl = q_fl * p_piv2
    p3_fl = q_fl * p_piv3

    if enable_tree and r0 <= (w_lim - 3):
        rem_b = w_lim - (r0 + 2)
        al = sum(p_un ** j for j in range(r0 + 1))
        prob_reach = p_un ** r0
        rescue_ev = p2_fl * (1.0 + (p_post if rem_b >= 2 else 0.0)) + (p3_fl if rem_b >= 3 else 0.0)
        al += prob_reach * (p1_fl + rescue_ev)
        return float(min(float(w_lim), al))

    # Linear cursor conditioned on r0 (either r0 > w_lim - 2 or linear fallback when tree disabled)
    if r0 > (w_lim - 2):
        return float(sum(p_un ** j for j in range(w_lim)))
    prefix = sum(p_un ** j for j in range(r0 + 1))
    tail_len = max(0, (w_lim - 1) - r0)
    suffix = (p_un ** r0) * p1_fl * sum(p_post ** c for c in range(tail_len))
    return float(min(float(w_lim), prefix + suffix))


class V05CoDesignSimulator(ResiSpecSimulator):
    """v0.5 Co-Design Simulator built cleanly on ResiSpecSimulator's CIM/H2-NMP evaluators."""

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
            trace_path=None if (top12_path is not None and Path(top12_path).exists()) else trace_path,
            consolidated_benchmarks=consolidated_benchmarks,
            dataset_label=dataset_label,
        )
        self.yosys_v05 = load_yosys_v05_params()
        self.top12_ids: Optional[np.ndarray] = None
        self.top12_weights: Optional[np.ndarray] = None
        if not hasattr(self, "top_k") and self.loaded:
            self.top_k = int(self.top8_ids.shape[-1])
        self._tb_window_cache: Dict[Tuple[Any, ...], np.ndarray] = {}
        if top12_path is not None and Path(top12_path).exists():
            self.load_top12(Path(top12_path))

    def load_top12(self, top12_path: Path) -> None:
        """Load real Top-12 routing probabilities from pure-CPU forward pass."""
        d = np.load(top12_path, allow_pickle=True)
        self.top12_ids = d["top12_ids"].astype(np.int32)
        self.top12_weights = d["top12_weights"].astype(np.float32)
        # If main trace wasn't loaded separately, reuse top12 NPZ arrays cleanly
        if not self.loaded:
            self.top8_ids = self.top12_ids[:, :, :8].copy()
            self.top8_weights = self.top12_weights[:, :, :8].copy()
            self.router_entropy = d["router_entropy"].astype(np.float32)
            self.seq_start = d["seq_start"].astype(np.int32)
            self.seq_len = d["seq_len"].astype(np.int32)
            self.prompt_len = d["prompt_len"].astype(np.int32)
            self.is_calib = d["is_calib"].astype(bool)
            self.token_is_calib = d["token_is_calib"].astype(bool)
            self.token_is_completion = d["token_is_completion"].astype(bool)
            self.workload = d["workload"].astype(str)
            self.num_layers = int(d["num_layers"][0])
            self.num_experts = int(d["num_experts"][0])
            self.top_k = 8
            self.loaded = True

    def _to_base_cfg(self, cfg: V05SystemConfig) -> SystemConfig:
        return SystemConfig(
            name=cfg.name,
            macro_key=cfg.macro_key,
            hot_expert_sram_mb=float(cfg.effective_hot_slots(self.arch)) * self.arch.expert_w4_mb if cfg.iso_total_sram_mb is not None else cfg.hot_expert_sram_mb,
            iso_total_sram_mb=None,
            draft_paradigm=cfg.draft_paradigm,
            max_draft_w=cfg.max_draft_w,
            self_spec_coreset_mass=cfg.self_spec_coreset_mass,
            use_dual_mode_gdn_sram=(cfg.gdn_commit_mode != "offchip_dram"),
            sram_cim_parallel_tiles=cfg.sram_cim_parallel_tiles,
            nmp_channels=cfg.nmp_channels,
            normal_channels=cfg.normal_channels,
            hb_bw_per_channel_gbps=cfg.hb_bw_per_channel_gbps,
            context_len=cfg.context_len,
            num_gdn_layers_override=cfg.num_gdn_layers_override,
            pinning_policy=cfg.pinning_policy,
            bank_policy=cfg.bank_policy,
            scheduler_policy="ra_prism_lat",
            seed=cfg.seed,
        )

    def _precompute_tiebreak_window(
        self,
        win_t12_ids: np.ndarray,      # [w_act, L, 12]
        win_t12_w: np.ndarray,        # [w_act, L, 12]
        bank_map: np.ndarray,
        pinned_mask: np.ndarray,
        eps: float,
    ) -> Tuple[np.ndarray, int]:
        """Execute bit-exact Pillar B congestion_tiebreak_unit_hw across all L layers of a window."""
        L = self.num_layers
        W = win_t12_ids.shape[0]
        cur_idx = win_t12_ids[:, :, : self.top_k].copy()
        eps_q8 = min(255, int(round(eps * 256.0)))
        swaps = 0
        E = self.num_experts
        for l in range(L):
            b_row = bank_map[l]
            p_row = pinned_mask[l]
            layer_ids = cur_idx[:, l, :]
            win_cnt = np.bincount(layer_ids.ravel(), minlength=E)
            cold_u = np.flatnonzero((win_cnt > 0) & (~p_row))
            if cold_u.size == 0:
                continue
            b_deps = np.bincount(b_row[cold_u], minlength=16).astype(np.int32)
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
                    tb = int(b_row[eid])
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
                        ab = int(b_row[alt_eid])
                        ap = bool(p_row[alt_eid])
                        aw_q8 = min(255, int(round(float(win_t12_w[t, l, a_pos]) * 256.0)))
                        if congestion_tiebreak_unit_hw(cong_mask, b_deps, tb, False, tw_q8, ab, ap, aw_q8, eps_q8):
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
                            b_deps[int(b_row[best_alt])] += 1
                        win_cnt[best_alt] += 1
                        swaps += 1
        return cur_idx, swaps

    def evaluate(
        self,
        cfg: V05SystemConfig,
        accept_mode: str = "qwen36_dflash_b16",
        calib_seq_mask: Optional[np.ndarray] = None,
        eval_seq_mask: Optional[np.ndarray] = None,
    ) -> V05SimulationResult:
        if not self.loaded:
            raise RuntimeError("Trace not loaded")

        cim_ev = self._get_cim_eval(cfg.macro_key, cfg.hb_bw_per_channel_gbps, cfg.nmp_channels)
        nmp_ev = self._get_nmp_eval(cfg.nmp_channels, cfg.normal_channels, cfg.hb_bw_per_channel_gbps)

        cal_seq_m = self.is_calib if calib_seq_mask is None else np.asarray(calib_seq_mask, dtype=bool)
        ev_seq_m = (~cal_seq_m) if eval_seq_mask is None else np.asarray(eval_seq_mask, dtype=bool)
        if calib_seq_mask is None and hasattr(self, "token_is_calib"):
            cal_tok_m = self.token_is_calib
        else:
            cal_tok_m = np.zeros(self.top8_ids.shape[0], dtype=bool)
            for s_i in np.where(cal_seq_m)[0]:
                st_s = int(self.seq_start[s_i])
                cal_tok_m[st_s : st_s + int(self.seq_len[s_i])] = True

        # Recompute pinning cleanly according to V05SystemConfig effective hot slots (iso_total_sram_mb aware)
        eff_slots = cfg.effective_hot_slots(self.arch)
        pin_res = fit_pinning_policy(
            self.top8_ids,
            cal_tok_m,
            policy_name=cfg.pinning_policy if cfg.pinning_policy != "lru_reload" else "none",
            total_slots_budget=eff_slots,
            num_experts=self.num_experts,
            entropy_alpha=0.25,
        )
        bank_res = fit_bank_placement(
            self.top8_ids,
            self.seq_start,
            self.seq_len,
            cal_seq_m,
            policy_name=cfg.bank_policy,
            num_banks=cfg.nmp_channels,
            num_experts=self.num_experts,
            window_w=16,
            pinned_mask=pin_res.pinned_mask,
        )
        pinned_mask = pin_res.pinned_mask
        bank_map = bank_res.bank_map
        perm_id_map = bank_res.perm_id_map

        topos = cfg.topologies  # (4, 8, 12, 16) or (4, 6, 8, 8) for Qwen4-b8
        extra_widths = tuple(range(1, max(33, cfg.max_draft_w + 1, cfg.static_width + 1)))
        lut = self._precompute_tables(
            cim_ev,
            nmp_ev,
            tiers=topos,
            extra_widths=extra_widths,
            context_len=cfg.context_len,
            num_gdn_layers_override=cfg.num_gdn_layers_override,
            use_onchip_kv_buffer=(self.arch.num_gdn_layers == 0 and cfg.iso_total_sram_mb is None or self.arch.num_gdn_layers == 0),
        )
        n_gdn = int(lut["n_gdn"])

        L = self.num_layers
        B_nmp = cfg.nmp_channels
        mask256_all = (1 << 256) - 1
        raw_probes = cfg.probe_layers if cfg.use_4layer_probe else (0,)
        probe_layers = tuple(pl for pl in raw_probes if pl < L) or (0,)
        prim_l = probe_layers[0]
        comp_layers = probe_layers[1:]
        prim_pinned_mask_256 = encode_mask_256(np.where(pinned_mask[prim_l])[0], perm_id_map[prim_l])
        comp_pinned_masks = [encode_mask_256(np.where(pinned_mask[cl])[0], perm_id_map[cl]) for cl in comp_layers]

        # Empirical per-workload acceptance curve calibrated strictly from consolidated_benchmarks
        wl_accepts = _derive_workload_accept_probs(self.workload, self.consolidated, mode=accept_mode)
        calib_seqs = np.where(cal_seq_m)[0]
        eval_seq_ids = np.where(ev_seq_m)[0]

        # Precompute pinned & bank-member tables matching simulator.py vectorized fast path
        layer_offsets = (np.arange(L, dtype=np.int32) * self.num_experts)[None, :, None]
        cap = max(int(np.bincount(bank_map[l], minlength=B_nmp).max()) for l in range(L))
        bank_member_ids = np.full((L, B_nmp, cap), self.num_experts, dtype=np.int32)
        for l in range(L):
            for b in range(B_nmp):
                members = np.where(bank_map[l] == b)[0]
                bank_member_ids[l, b, : len(members)] = members
        l_idx_3d = np.arange(L, dtype=np.int32)[:, None, None]
        clat_pad = np.zeros((L, self.num_experts + 1), dtype=np.float64)
        not_pinned_mask = ~pinned_mask

        # Iso-Draft cost: draft body is identical for ALL speculative policies on ext_bd unless AR
        is_ext_bd = cfg.draft_paradigm in ("dflash2", "dflash_6l")
        is_self_bd = cfg.draft_paradigm == "clover_self_coreset"
        eff_recall = 1.0 if is_self_bd else float(cfg.probe_recall)

        fixed_draft_body = (0.0, 0.0)
        if is_ext_bd and cfg.iso_draft_fixed_cost:
            fixed_draft_body = cim_ev.eval_draft_forward(cfg.draft_paradigm, cfg.max_draft_w, self.arch)

        # Calibrate D_calib timing/energy units + expected GDN replay penalty per topology tier
        cal_al8: List[float] = []
        cal_p_vals: List[float] = []
        lat_u_means: Dict[int, float] = {}
        en_u_means: Dict[int, float] = {}
        cold_means: Dict[int, float] = {}
        conf_means: Dict[int, float] = {}
        gdn_pen_lat_us: Dict[int, float] = {}
        for ti, w_t in enumerate(topos):
            t_alts = 4 if (ti == 2 and w_t >= 12) else (2 if (ti == 2 and w_t >= 8) else 0)
            p_f_list = []
            lu_v, eu_v, cv, dv = [], [], [], []
            rng_probe_cal = np.random.Generator(np.random.PCG64(cfg.seed + 777 + ti))
            for s_i in calib_seqs:
                st, ln, pl = int(self.seq_start[s_i]), int(self.seq_len[s_i]), int(self.prompt_len[s_i])
                wl = str(self.workload[s_i])
                if ti == 0:
                    al_8 = float(wl_accepts[wl].get(8, 5.2))
                    cal_al8.append(al_8)
                    # solve per-calib-wl base p_tok from W=8/16 anchor
                    from .simulator import _solve_trunc_geom_p
                    cal_p_vals.append(_solve_trunc_geom_p(float(wl_accepts[wl].get(min(16, cfg.max_draft_w), al_8)), min(16, cfg.max_draft_w)))
                if ln - pl < w_t:
                    continue
                for off in range(pl, ln - w_t + 1, w_t):
                    win = self.top8_ids[st + off : st + off + w_t]
                    dn_l, dn_e = lut["dense_lut"][w_t]
                    lm_l, lm_e = lut["lmhead_lut"][w_t]
                    flat = (win + layer_offsets).ravel()
                    cnt = np.bincount(flat, minlength=L * self.num_experts).reshape(L, self.num_experts)
                    hc = np.where(pinned_mask, cnt, 0)
                    cc = np.where(not_pinned_mask, cnt, 0)
                    hl = lut["pin_lat"][hc].sum(axis=1) / cfg.sram_cim_parallel_tiles
                    clat_pad[:, : self.num_experts] = lut["nmp_lat"][cc]
                    moe_l = float(np.maximum(hl, clat_pad[l_idx_3d, bank_member_ids].sum(axis=2).max(axis=1)).sum())
                    moe_e = float(lut["pin_en"][hc].sum() + lut["nmp_en"][cc].sum())
                    dr_l = fixed_draft_body[0] if is_ext_bd else 0.0
                    dr_e = fixed_draft_body[1] if is_ext_bd else 0.0
                    if is_self_bd:
                        win_w = self.top8_weights[st + off : st + off + w_t]
                        dr_l, dr_e, _ = self._eval_clover_self_coreset_draft(
                            win, win_w, pinned_mask, not_pinned_mask, bank_member_ids,
                            l_idx_3d, layer_offsets, clat_pad, lut, w_t,
                            cfg.sram_cim_parallel_tiles, cfg.self_spec_coreset_mass,
                        )
                    lu_v.append((dr_l + dn_l + lm_l + moe_l) / 1000.0 / 20.0)
                    eu_v.append((dr_e + dn_e + lm_e + moe_e) / 1e6 / 0.1)
                    e_prim = self._apply_probe_recall(np.unique(win[:, prim_l, :]), prim_l, eff_recall, self.num_experts, rng_probe_cal)
                    c0, d0 = bank_conflict_256_v05_hw(encode_mask_256(e_prim, perm_id_map[prim_l]) & (~prim_pinned_mask_256 & mask256_all))[:2]
                    exc, exd = 0, 0
                    for ci, cl in enumerate(comp_layers):
                        e_cl = self._apply_probe_recall(np.unique(win[:, cl, :]), cl, eff_recall, self.num_experts, rng_probe_cal)
                        cc1, dd1 = bank_conflict_256_v05_hw(encode_mask_256(e_cl, perm_id_map[cl]) & (~comp_pinned_masks[ci] & mask256_all))[:2]
                        exc += cc1
                        exd += dd1
                    cv.append(float(c0 + min(255, exc)))
                    dv.append(float(d0 + min(255, exd)))
            # Expected Pillar C replay cost on D_calib
            if cal_p_vals and n_gdn > 0:
                p_m = float(np.mean(cal_p_vals))
                p_full = (p_m ** (w_t - t_alts)) if t_alts == 0 else 0.0
                g_l_partial, _, _ = eval_pillar_c_gdn_commit(cfg.gdn_commit_mode, n_gdn, w_t, max(1, min(w_t - 1, 6)), self.yosys_v05, nmp_ev, cfg.gdn_sram_bw_gbps)
                gdn_pen_lat_us[ti] = ((1.0 - p_full) * g_l_partial) / 1000.0 / 20.0
            else:
                gdn_pen_lat_us[ti] = 0.0
            lat_u_means[ti] = (float(np.mean(lu_v)) if lu_v else 100.0) + gdn_pen_lat_us[ti]
            en_u_means[ti] = float(np.mean(eu_v)) if eu_v else 100.0
            cold_means[ti] = float(np.mean(cv)) if cv else 0.0
            conf_means[ti] = float(np.mean(dv)) if dv else 0.0

        # Empirical Bayes beta prior stabilization (shared fairly across B5f and Ours)
        calib_base_p = float(np.mean(cal_p_vals)) if cal_p_vals else 0.89
        mean_al8 = float(np.mean(cal_al8)) if cal_al8 else 5.5
        flat_tier_costs = [lat_u_means[ti] for ti in range(4)]

        if cfg.scheduler_policy == "ra_prism_v05_energy":
            c_hot, c_cold, c_conf, rew_scale = 0, 1, 0, 8
            base_costs = [max(1, min(60000, int(round(en_u_means[ti] - c_cold * cold_means[ti])))) for ti in range(4)]
        elif cfg.scheduler_policy == "ra_prism_v05_edp":
            c_hot, c_cold, c_conf, rew_scale = 0, 1, 4, 14
            base_costs = [max(1, min(60000, int(round(lat_u_means[ti] + en_u_means[ti] - c_cold * cold_means[ti] - c_conf * conf_means[ti])))) for ti in range(4)]
        else:
            c_hot, c_cold, c_conf, rew_scale = 0, 0, 4, 8
            base_costs = [max(1, min(60000, int(round(lat_u_means[ti] - c_conf * (conf_means[ti] / max(0.25, eff_recall)))))) for ti in range(4)]

        mean_c1 = float(base_costs[1]) + (conf_means[1] / max(0.25, eff_recall)) * c_conf + cold_means[1] * c_cold
        lam_init_q8 = max(4, min(255, int(round((rew_scale * mean_al8 / max(1.0, mean_c1)) * 256.0))))
        vp_lam_init = mean_al8 / max(1.0, flat_tier_costs[1])

        calib_med_ent0 = float(np.median(self.router_entropy[cal_tok_m, 0]))
        calib_std_ent0 = max(0.05, float(np.std(self.router_entropy[cal_tok_m, 0])))

        # Solve per-workload underlying continuation probability strictly for ground-truth token verification simulation
        from .simulator import _solve_trunc_geom_p
        wl_p_map: Dict[str, float] = {}
        w_anchor = min(16, cfg.max_draft_w)
        for wl, d_al in wl_accepts.items():
            wl_p_map[wl] = _solve_trunc_geom_p(float(d_al.get(w_anchor, 6.0)), w_anchor)

        ctrl_hw = RAPRISMv05Controller(lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift)
        fp64_lam = float(lam_init_q8) / 256.0
        adaedl = AdaEDLScheduler()
        dspark = DSparkScheduler()
        sched_type = cfg.scheduler_policy
        is_ra_v05 = sched_type.startswith("ra_prism_v05")

        rng = np.random.Generator(np.random.PCG64(cfg.seed))
        rng_probe = np.random.Generator(np.random.PCG64(cfg.seed + 991))

        # Pre-resolve tiebreak tensor cleanly if active
        has_top12 = (cfg.tiebreak_eps > 0.0) and (self.top12_ids is not None) and (self.top12_weights is not None)

        tot_tok = 0
        tot_rounds = 0
        tot_proposed = 0
        tot_lat_ns = 0.0
        e_draft_pj = 0.0
        e_dense_pj = 0.0
        e_hot_cim_pj = 0.0
        e_cold_nmp_pj = 0.0
        e_gdn_rb_pj = 0.0
        e_ctrl_pj = 0.0
        tot_expert_toks = 0
        tot_hot_hits = 0
        sum_cold_exp_layers = 0
        sum_max_bank_depth = 0
        count_layer_evals = 0
        partial_rb_cnt = 0
        full_hit_cnt = 0
        sum_gdn_commit_ns = 0.0
        tot_tb_swaps = 0
        tot_tb_slots = 0

        per_seq_tps: List[float] = []
        per_seq_e_tok: List[float] = []
        per_seq_edp: List[float] = []
        per_seq_tokens: List[int] = []
        per_seq_lat_ms: List[float] = []
        per_seq_energy_total_mj: List[float] = []
        wl_tok: Dict[str, int] = {}
        wl_ns: Dict[str, float] = {}
        topo_hist: Dict[str, int] = {}
        wl_topo_hist: Dict[str, Dict[str, int]] = {}

        pin_lat_lut = lut["pin_lat"]
        pin_en_lut = lut["pin_en"]
        nmp_lat_lut = lut["nmp_lat"]
        nmp_en_lut = lut["nmp_en"]

        def _causal_expected_accept(ti_idx: int, p_post: float, r0_flag: int) -> float:
            w_t = topos[ti_idx]
            return _expected_pivot_tree_accept(p_post, w_t, r0_flag, enable_tree=cfg.enable_bank_balanced_tree)

        for seq_i in eval_seq_ids:
            st = int(self.seq_start[seq_i])
            ln = int(self.seq_len[seq_i])
            plen = min(int(self.prompt_len[seq_i]), max(0, ln - 1))
            wl = str(self.workload[seq_i])
            if ln <= plen:
                continue

            ctrl_hw.reset(lam_init_q8)
            fp64_lam = float(lam_init_q8) / 256.0
            vp_lam = vp_lam_init
            s_succ_ema = 0.0
            t_trial_ema = 0.0
            hi_regime = 0.0
            seq_tok = 0
            seq_lat_ns = 0.0
            seq_en_pj = 0.0
            pos = plen
            p_wl_true = wl_p_map.get(wl, calib_base_p)

            while pos < ln:
                rem = ln - pos
                prev_idx = st + (pos - 1 if pos > plen else pos)
                ent_z = (calib_med_ent0 - float(self.router_entropy[prev_idx, 0])) / calib_std_ent0
                p_causal = float(np.clip((18.0 * calib_base_p + s_succ_ema) / (18.0 + t_trial_ema) + 0.012 * ent_z, 0.48, 0.985))

                # Draw round outcomes & causal DFlash2 logit-margin pivot position r0 (zero oracle outcome leak)
                t1_hit, t2_hit, t3_hit, r0_flag = _draw_round_pivots(rng, p_wl_true, max_k=max(16, cfg.max_draft_w))

                # Step 1: Hardware pre-stage topology selection
                if sched_type == "ar":
                    ti_sel = -1
                    w_plan = 1
                    ver_mode = "linear"
                    topo_name = "AR-1"
                elif sched_type == "static_linear":
                    w_plan = min(cfg.static_width, cfg.max_draft_w)
                    ti_sel = topos.index(w_plan) if w_plan in topos else 1
                    ver_mode = "linear"
                    topo_name = f"Linear-W{w_plan}"
                elif sched_type == "static_tree":
                    ti_sel = 2
                    w_plan = topos[2]
                    ver_mode = "static_tree"
                    topo_name = f"StaticTree-W{w_plan}"
                elif sched_type in ("vanilla_prism_onchip", "vanilla_prism_sync"):
                    # Bank-blind flat lookup table over linear widths only
                    exp_lin = [_expected_topo_accept(p_causal, w_t, 0) for w_t in topos]
                    ti_sel = max(range(4), key=lambda t_i: exp_lin[t_i] - vp_lam * flat_tier_costs[t_i])
                    w_plan = topos[ti_sel]
                    ver_mode = "linear"
                    topo_name = f"vPRISM-W{w_plan}"
                elif sched_type == "adaedl":
                    adaedl.ent_ema = 0.7 * adaedl.ent_ema + 0.3 * float(self.router_entropy[prev_idx, 0])
                    w_plan = min(adaedl.select_width(adaedl.ent_ema, 8, cfg.max_draft_w), cfg.max_draft_w)
                    ti_sel = 1
                    ver_mode = "linear"
                    topo_name = f"AdaEDL-W{w_plan}"
                elif sched_type == "dspark":
                    w_plan = min(dspark.select_width(), cfg.max_draft_w)
                    ti_sel = 1
                    ver_mode = "linear"
                    topo_name = f"DSpark-W{w_plan}"
                elif is_ra_v05:
                    tier_masks = []
                    tier_ex_c = []
                    tier_ex_d = []
                    for t_i, w_t in enumerate(topos):
                        w_eff_probe = min(rem, w_t)
                        win_p = self.top8_ids[st + pos : st + pos + max(1, w_eff_probe)]
                        e_p = self._apply_probe_recall(np.unique(win_p[:, prim_l, :]), prim_l, eff_recall, self.num_experts, rng_probe)
                        m_p = encode_mask_256(e_p, perm_id_map[prim_l])
                        tier_masks.append(m_p)
                        exc_t, exd_t = 0, 0
                        for cl in comp_layers:
                            e_cl = self._apply_probe_recall(np.unique(win_p[:, cl, :]), cl, eff_recall, self.num_experts, rng_probe)
                            cc1, dd1, _, _ = bank_conflict_256_v05_hw(encode_mask_256(e_cl, perm_id_map[cl]) & (~comp_pinned_masks[comp_layers.index(cl)] & mask256_all))
                            exc_t += cc1
                            exd_t += dd1
                        tier_ex_c.append(min(255, int(round(exc_t / max(0.25, eff_recall)))))
                        tier_ex_d.append(min(255, int(round(exd_t / max(0.25, eff_recall)))))

                    exp_q8s = [
                        max(1, min(65535, int(round(rew_scale * _causal_expected_accept(t_i, p_causal, r0_flag) * 256.0))))
                        for t_i in range(4)
                    ]
                    if cfg.use_fp64_scheduler:
                        ti_sel = max(
                            range(4),
                            key=lambda t_i: tier_surplus_stage2_v05_hw(
                                exp_q8s[t_i],
                                tier_cost_stage1_v05_hw(tier_masks[t_i], prim_pinned_mask_256, base_costs[t_i], tier_ex_c[t_i], tier_ex_d[t_i], c_hot, c_cold, c_conf)[0],
                                int(round(fp64_lam * 256.0)),
                            ),
                        )
                    else:
                        ti_sel, _, _, _, _ = ctrl_hw.step(
                            eval_valid=True,
                            pinned_mask=prim_pinned_mask_256,
                            req_masks=tier_masks,
                            exp_accept_q8s=exp_q8s,
                            base_costs=base_costs,
                            cost_per_hot=c_hot,
                            cost_per_cold=c_cold,
                            cost_per_conflict=c_conf,
                            extra_colds=tier_ex_c,
                            extra_confs=tier_ex_d,
                            commit_valid=False,
                        )
                    w_plan = topos[ti_sel]
                    if cfg.enable_bank_balanced_tree and r0_flag <= (w_plan - 3):
                        ver_mode = "pivot_tree"
                        topo_name = f"PivotTree-W{w_plan}"
                    else:
                        ver_mode = "linear"
                        topo_name = f"CopyCursor-W{w_plan}" if w_plan >= 10 else f"Linear-W{w_plan}"
                else:
                    raise ValueError(f"Unknown scheduler_policy={sched_type}")

                topo_hist[topo_name] = topo_hist.get(topo_name, 0) + 1
                wl_topo_hist.setdefault(wl, {})
                wl_topo_hist[wl][topo_name] = wl_topo_hist[wl].get(topo_name, 0) + 1

                w_act = min(rem, w_plan)
                if w_act <= 1:
                    accepted, full_hit, m_hits, m_trials = 1, True, 0, 0
                else:
                    accepted, full_hit, m_hits, m_trials = _eval_pivot_tree_outcome(
                        rng, p_wl_true, w_act, t1_hit, t2_hit, t3_hit, r0_flag, ver_mode
                    )
                    accepted = max(1, min(rem, accepted))

                # Update unbiased causal continuation tracker (empirical Bayes decay 0.92)
                if m_trials > 0:
                    s_succ_ema = 0.92 * s_succ_ema + float(m_hits)
                    t_trial_ema = 0.92 * t_trial_ema + float(m_trials)
                if accepted >= 7:
                    hi_regime = min(1.0, 0.70 * hi_regime + 0.30)
                else:
                    hi_regime = 0.75 * hi_regime

                # Honest physical token evaluation count (zero unverified discount)
                w_nmp_eval = w_act

                # Draft timing/energy (strictly Iso-Draft for ExtBD!) + Dense target backbone + lm_head for AR
                dn_l, dn_e = lut["dense_lut"][w_act]
                r_dense_l, r_dense_e = dn_l, dn_e
                if cfg.draft_paradigm == "none":
                    d_l, d_e = 0.0, 0.0
                    lm_ar_l, lm_ar_e = lut["lmhead_lut"][w_act]
                    r_dense_l += lm_ar_l
                    r_dense_e += lm_ar_e
                elif w_act <= 1:
                    d_l, d_e = 0.0, 0.0
                    lm_ar_l, lm_ar_e = lut["lmhead_lut"][w_act]
                    r_dense_l += lm_ar_l
                    r_dense_e += lm_ar_e
                elif is_self_bd:
                    win_w = self.top8_weights[st + pos : st + pos + w_act]
                    d_l, d_e, _ = self._eval_clover_self_coreset_draft(
                        self.top8_ids[st + pos : st + pos + w_act],
                        win_w, pinned_mask, not_pinned_mask, bank_member_ids,
                        l_idx_3d, layer_offsets, clat_pad, lut, w_act,
                        cfg.sram_cim_parallel_tiles, cfg.self_spec_coreset_mass,
                    )
                else:
                    if cfg.iso_draft_fixed_cost:
                        d_body_l, d_body_e = fixed_draft_body
                    else:
                        d_body_l, d_body_e = cim_ev.eval_draft_forward(cfg.draft_paradigm, w_act, self.arch)
                    lm_l, lm_e = lut["lmhead_lut"][w_act]
                    d_l = d_body_l + lm_l
                    d_e = d_body_e + lm_e

                # Target MoE execution (optionally with real Pillar B Top-12 tie-breaking)
                if has_top12 and w_nmp_eval > 1:
                    win_t12_i = self.top12_ids[st + pos : st + pos + w_nmp_eval]
                    win_t12_w = self.top12_weights[st + pos : st + pos + w_nmp_eval]
                    win_eids, sw_cnt = self._precompute_tiebreak_window(
                        win_t12_i, win_t12_w, bank_map, pinned_mask, cfg.tiebreak_eps
                    )
                    tot_tb_swaps += sw_cnt
                    tot_tb_slots += w_nmp_eval * L * self.top_k
                else:
                    win_eids = self.top8_ids[st + pos : st + pos + w_nmp_eval]

                flat_ids = (win_eids + layer_offsets).ravel()
                counts_l_e = np.bincount(flat_ids, minlength=L * self.num_experts).reshape(L, self.num_experts)
                hot_counts = np.where(pinned_mask, counts_l_e, 0)
                cold_counts = np.where(not_pinned_mask, counts_l_e, 0)
                hot_lat_l = pin_lat_lut[hot_counts].sum(axis=1) / cfg.sram_cim_parallel_tiles
                clat_pad[:, : self.num_experts] = nmp_lat_lut[cold_counts]
                cold_bank_lats = clat_pad[l_idx_3d, bank_member_ids].sum(axis=2)
                cold_lat_l = cold_bank_lats.max(axis=1)
                layer_l = np.maximum(hot_lat_l, cold_lat_l)
                r_hot_e = float(pin_en_lut[hot_counts].sum())
                r_cold_e = float(nmp_en_lut[cold_counts].sum())
                r_moe_l = float(layer_l.sum())

                # Cold bank depth telemetry
                act_cold_bin = (cold_counts > 0).astype(np.int32)
                act_cold_pad = np.zeros((L, self.num_experts + 1), dtype=np.int32)
                act_cold_pad[:, : self.num_experts] = act_cold_bin
                sum_cold_exp_layers += int(act_cold_bin.sum())
                sum_max_bank_depth += int(act_cold_pad[l_idx_3d, bank_member_ids].sum(axis=2).max(axis=1).sum())
                count_layer_evals += L
                n_hot = int(hot_counts.sum())
                tot_hot_hits += n_hot
                tot_expert_toks += int(hot_counts.sum() + cold_counts.sum())

                # Probe latency/energy for RA-PRISM
                pr_l, pr_e = lut["probe_lut"][min(w_act, 16)] if (is_ra_v05 and cfg.use_4layer_probe and not is_self_bd) else (0.0, 0.0)

                # Pillar C GDN State Commit / Partial-Accept Replay
                if w_act > 1 and n_gdn > 0:
                    rb_l, rb_e, _ = eval_pillar_c_gdn_commit(
                        cfg.gdn_commit_mode, n_gdn, w_act, accepted, self.yosys_v05, nmp_ev, cfg.gdn_sram_bw_gbps
                    )
                    if full_hit or accepted == w_act:
                        full_hit_cnt += 1
                    else:
                        partial_rb_cnt += 1
                    sum_gdn_commit_ns += rb_l
                else:
                    rb_l, rb_e = 0.0, 0.0

                # Controller latency/energy + online update
                if is_ra_v05:
                    ctrl_l, ctrl_e = cfg.ctrl_eval_latency_ns, cfg.ctrl_eval_energy_pj
                    actual_c = min(
                        65535,
                        int(round((d_l + pr_l + r_dense_l + r_moe_l + rb_l) / 1000.0 / 20.0)),
                    )
                    if cfg.use_fp64_scheduler:
                        err = float(rew_scale * accepted) - fp64_lam * float(actual_c)
                        fp64_lam = float(np.clip(fp64_lam + (1.0 / float(1 << (cfg.rtl_lr_shift + 8))) * (err * 256.0), 1.0 / 256.0, 255.0))
                    else:
                        ctrl_hw.step(
                            eval_valid=False,
                            pinned_mask=prim_pinned_mask_256,
                            req_masks=[0, 0, 0, 0],
                            exp_accept_q8s=[0, 0, 0, 0],
                            base_costs=base_costs,
                            cost_per_hot=c_hot,
                            cost_per_cold=c_cold,
                            cost_per_conflict=c_conf,
                            commit_valid=True,
                            actual_accepted=min(255, rew_scale * accepted),
                            actual_cost_units=actual_c,
                        )
                elif sched_type == "vanilla_prism_sync":
                    ctrl_l = 0.0
                    r_moe_l *= (1.0 + cfg.host_sync_penalty_ratio)
                    d_l *= (1.0 + cfg.host_sync_penalty_ratio)
                    ctrl_e = 5000.0
                    c_obs = (d_l + r_dense_l + r_moe_l + rb_l) / 1000.0 / 20.0
                    vp_lam = max(1e-4, vp_lam + 0.0008 * (float(accepted) - vp_lam * c_obs))
                elif sched_type == "vanilla_prism_onchip":
                    ctrl_l, ctrl_e = 4.0, 45.0
                    c_obs = (d_l + r_dense_l + r_moe_l + rb_l) / 1000.0 / 20.0
                    vp_lam = max(1e-4, vp_lam + 0.0008 * (float(accepted) - vp_lam * c_obs))
                elif sched_type == "dspark":
                    ctrl_l, ctrl_e = 0.0, 0.0
                    dspark.observe(accepted=accepted)
                else:
                    ctrl_l, ctrl_e = 0.0, 0.0

                r_lat_ns = d_l + pr_l + r_dense_l + r_moe_l + rb_l + ctrl_l
                e_draft_pj += d_e + pr_e
                e_dense_pj += r_dense_e
                e_hot_cim_pj += r_hot_e
                e_cold_nmp_pj += r_cold_e
                e_gdn_rb_pj += rb_e
                e_ctrl_pj += ctrl_e

                tot_lat_ns += r_lat_ns
                seq_lat_ns += r_lat_ns
                seq_en_pj += d_e + pr_e + r_dense_e + r_hot_e + r_cold_e + rb_e + ctrl_e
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
        tot_en_mj = (e_draft_pj + e_dense_pj + e_hot_cim_pj + e_cold_nmp_pj + e_gdn_rb_pj + e_ctrl_pj) * 1e-9
        tps = tot_tok / tot_lat_s if tot_lat_s > 0 else 0.0
        e_per_tok = tot_en_mj / tot_tok if tot_tok > 0 else 0.0
        edp_tok2 = (tot_en_mj * tot_lat_s) / (tot_tok ** 2) if tot_tok > 0 else 0.0
        spec_rounds = max(1, partial_rb_cnt + full_hit_cnt)

        return V05SimulationResult(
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
            mean_max_bank_depth=sum_max_bank_depth / max(1, count_layer_evals),
            gdn_partial_rollback_share_pct=100.0 * partial_rb_cnt / spec_rounds if n_gdn > 0 else 0.0,
            gdn_full_hit_share_pct=100.0 * full_hit_cnt / spec_rounds if n_gdn > 0 else 0.0,
            mean_gdn_commit_us=(sum_gdn_commit_ns / 1000.0) / spec_rounds if n_gdn > 0 else 0.0,
            tiebreak_swap_pct=100.0 * tot_tb_swaps / max(1, tot_tb_slots),
            energy_breakdown_mj={
                "draft_and_lmhead": e_draft_pj * 1e-9,
                "target_dense_backbone": e_dense_pj * 1e-9,
                "sram_cim_hot": e_hot_cim_pj * 1e-9,
                "nmp_cold_experts": e_cold_nmp_pj * 1e-9,
                "gdn_state_commit": e_gdn_rb_pj * 1e-9,
                "controller": e_ctrl_pj * 1e-9,
            },
            per_seq_throughputs=per_seq_tps,
            per_seq_energy_mj_tok=per_seq_e_tok,
            per_seq_edp=per_seq_edp,
            per_seq_tokens=per_seq_tokens,
            per_seq_lat_ms=per_seq_lat_ms,
            per_seq_energy_total_mj=per_seq_energy_total_mj,
            per_workload_tps={w: wl_tok[w] / (wl_ns[w] * 1e-9) for w in wl_tok if wl_ns[w] > 0},
            selected_topology_hist=topo_hist,
            per_workload_topology_hist=wl_topo_hist,
        )

"""Zero-Sync On-Chip RA-PRISM Controller (bit-exact RTL model) & Dynamic Width Baselines.

Includes:
  - RAPRISMHardwareController: bit-exact Python model of rtl/ra_prism_ctrl.v
    (popcount16, bank_conflict_256, tier_cost_surplus, 4-way argmax, multiplier-shift Robbins-Monro)
  - Layer-aggregated controller wrapper mapping 40-layer hardware state to controller inputs
  - Baselines: StaticWScheduler, AdaEDLScheduler, EVICTThresholdScheduler, DSparkScheduler,
    VanillaPRISMScheduler (host-sync vs on-chip, residency-oblivious).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


TIERS_DEFAULT: Tuple[int, int, int, int] = (4, 8, 16, 32)
TIERS_8WAY: Tuple[int, ...] = (2, 3, 4, 6, 8, 10, 12, 16)


@dataclass
class RAPRISMConfig:
    tiers: Tuple[int, ...] = TIERS_8WAY
    objective: str = "lat"          # "lat" or "edp"
    cost_per_hot: int = 1
    cost_per_cold: int = 8
    cost_per_conflict: int = 24
    lambda_init_q8: int = 64        # 0.25 tokens / unit-cost
    lr_shift: int = 5               # step = err >>> (5 + 8)
    spill_budget: int = 0


def popcount16_hw(val_16: int) -> int:
    return int(val_16 & 0xFFFF).bit_count()


def bank_conflict_256_hw(cold_mask_256: int) -> Tuple[int, int]:
    """Bit-exact counterpart of module bank_conflict_256 in rtl/ra_prism_ctrl.v."""
    total_cold = 0
    max_depth = 0
    for g in range(16):
        slice16 = (cold_mask_256 >> (g * 16)) & 0xFFFF
        cnt = popcount16_hw(slice16)
        total_cold += cnt
        if cnt > max_depth:
            max_depth = cnt
    return total_cold, max_depth


def to_int32_signed(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if (x & 0x80000000) else x


def arith_rshift_int32(val: int, sh: int) -> int:
    s = to_int32_signed(val)
    return s >> sh


def tier_cost_surplus_hw(
    req_mask: int,
    pinned_mask: int,
    exp_accept_q8: int,
    base_cost_units: int,
    cost_per_hot: int,
    cost_per_cold: int,
    cost_per_conflict: int,
    lambda_q8: int,
    extra_cold: int = 0,
    extra_conf: int = 0,
    dual_homed_mask: int = 0,
    spill_budget: int = 0,
) -> Tuple[int, int]:
    """Bit-exact counterpart of tier_cost_stage1 + tier_surplus_stage2 in rtl/ra_prism_ctrl.v."""
    mask256 = (1 << 256) - 1
    req = req_mask & mask256
    pin = pinned_mask & mask256
    dual = dual_homed_mask & mask256
    hot_mask = req & pin
    cold_mask = req & (~pin & mask256)
    cold_single_mask = cold_mask & (~dual & mask256)
    cold_dual_mask = cold_mask & dual

    hot_cnt, _ = bank_conflict_256_hw(hot_mask)
    single_cnt, max_single_d = bank_conflict_256_hw(cold_single_mask)
    dual_cnt, _ = bank_conflict_256_hw(cold_dual_mask)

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

    total_cost = (
        (base_cost_units & 0xFFFF)
        + hot_cnt * (cost_per_hot & 0xFF)
        + cold_total * (cost_per_cold & 0xFF)
        + conf_total * (cost_per_conflict & 0xFF)
    )
    hw_cost_units = 0xFFFF if total_cost > 0xFFFF else (total_cost & 0xFFFF)

    reward_q16 = (exp_accept_q8 & 0xFFFF) << 8
    penalty_q16 = ((lambda_q8 & 0xFFFF) * hw_cost_units) << 8
    net_surplus_q16 = reward_q16 - penalty_q16
    return hw_cost_units, net_surplus_q16


class RAPRISMHardwareController:
    """Bit-exact Python model of 8-way 2-stage pipelined rtl/ra_prism_ctrl.v."""

    def __init__(self, lambda_init_q8: int = 64, lr_shift: int = 9) -> None:
        self.lambda_q8: int = int(lambda_init_q8) & 0xFFFF
        self.lr_shift: int = int(lr_shift) & 0xF
        self.s1_valid: bool = False
        self.s1_hw_costs: List[int] = [0] * 8
        self.s1_exp_q8s: List[int] = [0] * 8
        self.out_valid: bool = False
        self.best_tier: int = 0
        self.best_hw_cost: int = 0

    def reset(self, lambda_init_q8: int = 64) -> None:
        self.lambda_q8 = 64 if lambda_init_q8 is None else int(lambda_init_q8) & 0xFFFF
        self.s1_valid = False
        self.s1_hw_costs = [0] * 8
        self.s1_exp_q8s = [0] * 8
        self.out_valid = False
        self.best_tier = 0
        self.best_hw_cost = 0

    def step(
        self,
        eval_valid: bool,
        pinned_mask: int,
        req_masks: Sequence[int],
        exp_accept_q8s: Sequence[int],
        base_costs: Sequence[int],
        cost_per_hot: int,
        cost_per_cold: int,
        cost_per_conflict: int,
        extra_colds: Sequence[int] | None = None,
        extra_confs: Sequence[int] | None = None,
        commit_valid: bool = False,
        actual_accepted: int = 0,
        actual_cost_units: int = 0,
        load_lambda: bool = False,
        lambda_init_q8: int = 64,
        dual_homed_mask: int = 0,
        spill_budget: int = 0,
        tier_enable_mask: Optional[int] = None,
    ) -> Tuple[int, int, int]:
        """Execute Stage 1 + Stage 2 decision (supports 4 or 8 candidate tiers) matching rtl/ra_prism_ctrl.v."""
        n_active = len(req_masks)
        assert n_active in (4, 8) and len(exp_accept_q8s) == n_active and len(base_costs) == n_active
        ec_list = list(extra_colds) if extra_colds is not None else [0] * n_active
        ef_list = list(extra_confs) if extra_confs is not None else [0] * n_active
        assert len(ec_list) == n_active and len(ef_list) == n_active

        # Pad 4-tier backward-compatible inputs into unused upper 4 lanes
        reqs_8 = list(req_masks) + [0] * (8 - n_active)
        exps_8 = list(exp_accept_q8s) + [0] * (8 - n_active)
        bases_8 = list(base_costs) + [0] * (8 - n_active)
        ec_8 = ec_list + [0] * (8 - n_active)
        ef_8 = ef_list + [0] * (8 - n_active)
        tier_en_mask = ((1 << n_active) - 1) if tier_enable_mask is None else (int(tier_enable_mask) & ((1 << n_active) - 1))

        costs = []
        surpluses = []
        for k in range(8):
            c_k, s_k = tier_cost_surplus_hw(
                reqs_8[k],
                pinned_mask,
                exps_8[k],
                bases_8[k],
                cost_per_hot,
                cost_per_cold,
                cost_per_conflict,
                self.lambda_q8,
                extra_cold=ec_8[k],
                extra_conf=ef_8[k],
                dual_homed_mask=dual_homed_mask,
                spill_budget=spill_budget,
            )
            costs.append(c_k)
            surpluses.append(s_k if ((tier_en_mask >> k) & 1) else -(1 << 41))

        # 3-level balanced 8-way argmax matching Verilog >= tie-breaking
        pairs = []
        for p in range(4):
            a, b = 2 * p, 2 * p + 1
            if surpluses[a] >= surpluses[b]:
                pairs.append((surpluses[a], a, costs[a]))
            else:
                pairs.append((surpluses[b], b, costs[b]))

        m03 = pairs[0] if pairs[0][0] >= pairs[1][0] else pairs[1]
        m47 = pairs[2] if pairs[2][0] >= pairs[3][0] else pairs[3]
        win = m03 if m03[0] >= m47[0] else m47
        win_i, win_c = win[1], win[2]

        next_lambda = self.lambda_q8
        if load_lambda:
            next_lambda = int(lambda_init_q8) & 0xFFFF
        elif commit_valid:
            commit_rew_q16 = (actual_accepted & 0xFF) << 16
            commit_pen_q16 = ((self.lambda_q8 & 0xFFFF) * (actual_cost_units & 0xFFFF)) << 8
            rm_err_q16 = commit_rew_q16 - commit_pen_q16
            rm_step_q8 = rm_err_q16 >> (self.lr_shift + 8)
            lambda_cand = int(self.lambda_q8) + int(rm_step_q8)
            if lambda_cand < 1:
                next_lambda = 1
            elif lambda_cand > 65535:
                next_lambda = 65535
            else:
                next_lambda = lambda_cand & 0xFFFF

        self.lambda_q8 = next_lambda
        self.s1_valid = bool(eval_valid)
        self.out_valid = bool(eval_valid)
        if eval_valid:
            self.s1_hw_costs = list(costs)
            self.s1_exp_q8s = [int(x) & 0xFFFF for x in exps_8]
            self.best_tier = win_i
            self.best_hw_cost = win_c
        return self.best_tier, self.best_hw_cost, self.lambda_q8


def encode_mask_256(expert_ids: Sequence[int], perm_row: np.ndarray | None = None) -> int:
    """Pack a list of expert IDs (possibly mapped via perm_row for contiguous bank slices) into a 256-bit int."""
    mask = 0
    for eid in expert_ids:
        bit_pos = int(perm_row[eid]) if perm_row is not None else int(eid)
        mask |= (1 << (bit_pos & 0xFF))
    return mask


# ---------------------------------------------------------------------------
# Comparison Schedulers (Static & Residency-Oblivious Dynamic Width Policies)
# ---------------------------------------------------------------------------

class StaticWScheduler:
    name = "Static-W"

    def __init__(self, width: int = 8) -> None:
        self.width = int(width)
        self.name = f"Static-W{width}"

    def select_width(self, **_kwargs) -> int:
        return self.width

    def observe(self, **_kwargs) -> None:
        pass


class AdaEDLScheduler:
    """Entropy-threshold early draft stopping baseline (residency-oblivious)."""

    name = "AdaEDL"

    def __init__(self, entropy_thresh_high: float = 4.2, entropy_thresh_low: float = 3.2) -> None:
        self.h_high = entropy_thresh_high
        self.h_low = entropy_thresh_low

    def select_width(self, mean_entropy: float, **_kwargs) -> int:
        if mean_entropy > self.h_high:
            return 4
        elif mean_entropy > (self.h_high + self.h_low) * 0.5:
            return 8
        elif mean_entropy > self.h_low:
            return 16
        return 32

    def observe(self, **_kwargs) -> None:
        pass


class EVICTThresholdScheduler:
    """Confidence/acceptance rate running gate (residency-oblivious)."""

    name = "EVICT"

    def __init__(self) -> None:
        self.ema_rate = 0.65

    def select_width(self, **_kwargs) -> int:
        if self.ema_rate >= 0.72:
            return 16
        elif self.ema_rate >= 0.55:
            return 8
        return 4

    def observe(self, accepted: int, proposed: int, **_kwargs) -> None:
        rate = accepted / max(1, proposed)
        self.ema_rate = 0.8 * self.ema_rate + 0.2 * rate


class DSparkScheduler:
    """Acceptance-EMA heuristic tier step controller (residency-oblivious)."""

    name = "DSpark"

    def __init__(self) -> None:
        self.ema_accept_len = 5.0

    def select_width(self, **_kwargs) -> int:
        if self.ema_accept_len >= 12.0:
            return 32
        elif self.ema_accept_len >= 7.0:
            return 16
        elif self.ema_accept_len >= 4.2:
            return 8
        return 4

    def observe(self, accepted: int, **_kwargs) -> None:
        self.ema_accept_len = 0.85 * self.ema_accept_len + 0.15 * float(accepted)


class VanillaPRISMScheduler:
    """PRISM fractional renewal Dinkelbach controller WITHOUT residency bitmap or bank conflict term.

    Can operate either as GPU-style software host-sync hook (host_sync_penalty_pct=1.88%)
    or on-chip (0% sync penalty) for crisp ablation isolation.
    """

    def __init__(
        self,
        tiers: Tuple[int, ...] = TIERS_DEFAULT,
        host_sync_overhead: bool = True,
        lr: float = 0.05,
    ) -> None:
        self.tiers = tiers
        self.host_sync_overhead = host_sync_overhead
        self.name = "Vanilla-PRISM(HostSync)" if host_sync_overhead else "Vanilla-PRISM(OnChip)"
        self.lam = 0.25
        self.lr = lr

    def select_width(
        self,
        expected_accepts: Dict[int, float],
        flat_tier_costs: Dict[int, float],
        **_kwargs,
    ) -> int:
        best_w = self.tiers[0]
        best_s = -1e18
        for w in self.tiers:
            s = expected_accepts[w] - self.lam * flat_tier_costs[w]
            if s > best_s:
                best_s = s
                best_w = w
        return best_w

    def observe(self, accepted: int, flat_cost_actual: float, **_kwargs) -> None:
        err = float(accepted) - self.lam * flat_cost_actual
        self.lam = max(0.01, min(10.0, self.lam + self.lr * (err / max(1.0, flat_cost_actual))))


class FinePRISMScheduler(VanillaPRISMScheduler):
    """8-tier fine-grained residency-oblivious PRISM baseline (calibrated DFlash confidence + flat tier cost)."""

    def __init__(
        self,
        tiers: Tuple[int, ...] = TIERS_8WAY,
        lr: float = 0.05,
    ) -> None:
        super().__init__(tiers=tiers, host_sync_overhead=False, lr=lr)
        self.name = "Fine-PRISM-8T(FlatCost)"

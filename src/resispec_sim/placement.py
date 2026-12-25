"""Offline Calibration-Only Expert Pinning & Co-Activation Graph-Coloring Bank Placement.

Zero-Leakage Guarantee:
  All statistics (activation counts, Shannon entropy, co-activation edges) are computed
  STRICTLY from calibration tokens (token_is_calib == True). Mutating any held-out test
  token produces zero change in pinning_mask or bank_assignment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class PinningResult:
    """Result of offline expert pinning allocation across L layers x E experts."""

    policy_name: str
    total_slots_budget: int
    per_layer_k: np.ndarray          # [L] int32
    pinned_mask: np.ndarray          # [L, E] bool (True => pinned in SRAM-CIM)
    layer_entropy_nats: np.ndarray   # [L] float64 on calib
    calib_hit_rate: float


@dataclass(frozen=True)
class BankPlacementResult:
    """Mapping from expert ID e in [0, E-1] to 3D-HB NMP bank b in [0, B_nmp-1], per layer."""

    policy_name: str
    num_banks: int
    bank_map: np.ndarray             # [L, E] int32, bank index in [0, num_banks-1]
    perm_id_map: np.ndarray          # [L, E] int32, rearranged index so bits [b*cap : (b+1)*cap] form bank b
    has_shadow_bank: Optional[np.ndarray] = None      # [L, E] bool (Po2 dual-homed experts)
    shadow_bank_map: Optional[np.ndarray] = None      # [L, E] int32 secondary bank b2 != bank_map
    dual_homed_perm_mask: Optional[Tuple[int, ...]] = None  # [L] 256-bit int masks in perm_id_map bit order


def _validate_calib_inputs(top_ids: np.ndarray, token_is_calib: np.ndarray) -> np.ndarray:
    if top_ids.ndim != 3:
        raise ValueError(f"Expected top_ids shape [N_tok, L, top_k], got {top_ids.shape}")
    if token_is_calib.ndim != 1 or token_is_calib.shape[0] != top_ids.shape[0]:
        raise ValueError("token_is_calib must match first dimension of top_ids")
    calib_ids = top_ids[token_is_calib]
    if calib_ids.shape[0] == 0:
        raise ValueError("Calibration split is empty; refusing to fit on test data.")
    return calib_ids


def compute_calib_expert_probs_and_entropy(
    top_ids: np.ndarray,
    token_is_calib: np.ndarray,
    num_experts: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-layer expert activation frequency and Shannon entropy strictly on calib split."""
    calib_ids = _validate_calib_inputs(top_ids, token_is_calib)
    _, L, top_k = calib_ids.shape
    counts = np.zeros((L, num_experts), dtype=np.float64)
    for l in range(L):
        flat = calib_ids[:, l, :].ravel()
        counts[l] = np.bincount(flat, minlength=num_experts)
    # Activation probability per top-k slot (sums to 1.0 over experts; also equals expected fraction of top-k slots hit)
    probs = counts / np.maximum(1.0, counts.sum(axis=1, keepdims=True))
    p_nz = np.where(probs > 1e-12, probs, 1.0)
    entropy = -np.sum(np.where(probs > 1e-12, probs * np.log(p_nz), 0.0), axis=1)
    return probs, entropy


def fit_pinning_policy(
    top_ids: np.ndarray,
    token_is_calib: np.ndarray,
    policy_name: str,
    total_slots_budget: int,
    num_experts: int = 256,
    entropy_alpha: float = 0.25,
) -> PinningResult:
    """Fit SRAM-CIM hot-expert pinning strictly on calibration tokens.

    Policies:
      - 'none': 0 experts pinned (all in NMP)
      - 'uniform_topk': equal top-k per layer (greedy on probability within each layer)
      - 'entropy_nonuniform': global marginal-gain greedy across (layer, expert) pairs,
        multiplying raw activation mass p_{l,e} by (1 + alpha * (1 - H_l / ln(E))) or layer
        conflict criticality to concentrate limited SRAM budget on low-entropy/skewed layers
        where each pinned slot yields maximal NMP miss-rate reduction.
    """
    probs, entropy = compute_calib_expert_probs_and_entropy(top_ids, token_is_calib, num_experts)
    L, E = probs.shape
    max_total = L * E
    budget = max(0, min(int(total_slots_budget), max_total))
    pinned = np.zeros((L, E), dtype=bool)
    per_layer_k = np.zeros(L, dtype=np.int32)

    if policy_name == "none" or budget == 0:
        calib_hit = float(np.sum(probs * pinned) / L)
        return PinningResult(policy_name, budget, per_layer_k, pinned, entropy, calib_hit)

    if policy_name == "uniform_topk":
        base_k = budget // L
        rem = budget % L
        for l in range(L):
            k_l = min(E, base_k + (1 if l < rem else 0))
            if k_l > 0:
                order = np.argsort(-probs[l], kind="mergesort")
                pinned[l, order[:k_l]] = True
                per_layer_k[l] = k_l
    elif policy_name == "entropy_nonuniform":
        # Normalized skew bonus: lower entropy -> sharper heavy-hitters -> higher marginal return per SRAM slot
        h_norm = entropy / np.log(float(E))
        layer_weight = 1.0 + entropy_alpha * (1.0 - h_norm)
        # Note: if pure hit rate maximization is desired (alpha=0), probs * 1.0 IS the exact
        # globally optimal separable knapsack solution because MarginalHit(l, e) = probs[l, e] / L!
        # Let's check exact marginal score: p_{l,e} * layer_weight[l].
        scores = probs * layer_weight[:, None]
        flat_order = np.argsort(-scores.ravel(), kind="mergesort")[:budget]
        rows, cols = np.unravel_index(flat_order, (L, E))
        pinned[rows, cols] = True
        per_layer_k = np.sum(pinned, axis=1, dtype=np.int32)
    else:
        raise ValueError(f"Unknown pinning policy: {policy_name}")

    calib_hit = float(np.sum(probs * pinned) / L)
    return PinningResult(policy_name, budget, per_layer_k, pinned, entropy, calib_hit)


def _extract_calib_coactivation(
    top_ids: np.ndarray,
    seq_start: np.ndarray,
    seq_len: np.ndarray,
    is_calib: np.ndarray,
    num_experts: int = 256,
    window_w: int = 16,
) -> np.ndarray:
    """Compute symmetric [L, E, E] co-activation counts within calibration verification windows."""
    L = top_ids.shape[1]
    coact = np.zeros((L, num_experts, num_experts), dtype=np.float64)
    calib_seq_indices = np.where(is_calib)[0]
    if len(calib_seq_indices) == 0:
        raise ValueError("No calibration sequences available for bank graph-coloring.")

    for s_idx in calib_seq_indices:
        st = int(seq_start[s_idx])
        ln = int(seq_len[s_idx])
        for off in range(0, ln, window_w):
            win = top_ids[st + off : st + min(ln, off + window_w)]  # [W', L, top_k]
            for l in range(L):
                u = np.unique(win[:, l, :])
                if u.size > 1:
                    coact[l][np.ix_(u, u)] += 1.0
    for l in range(L):
        np.fill_diagonal(coact[l], 0.0)
    return coact


def fit_bank_placement(
    top_ids: np.ndarray,
    seq_start: np.ndarray,
    seq_len: np.ndarray,
    is_calib: np.ndarray,
    policy_name: str = "coact_graph_coloring",
    num_banks: int = 16,
    num_experts: int = 256,
    window_w: int = 16,
    pinned_mask: np.ndarray | None = None,
    shadow_replication_ratio: float = 0.0,
) -> BankPlacementResult:
    """Assign each expert e in each layer to one (or Po2 two) of num_banks NMP banks.

    In 'coact_graph_coloring' / 'po2_coact_graph_coloring', cold experts with high
    co-activation weight within W-token verification windows (strictly on calib seqs)
    are placed into DISJOINT NMP banks via balanced greedy graph coloring. When
    shadow_replication_ratio > 0, top conflict-degree cold experts receive a disjoint
    secondary shadow bank b2 != b1 via Po2 greedy edge coloring.
    """
    L = top_ids.shape[1]
    cap = (num_experts + num_banks - 1) // num_banks
    hw_stride = 16 if (num_banks == 16 and cap <= 16) else cap
    bank_map = np.zeros((L, num_experts), dtype=np.int32)
    perm_id_map = np.zeros((L, num_experts), dtype=np.int32)
    has_shadow = np.zeros((L, num_experts), dtype=bool)
    shadow_bank_map = np.zeros((L, num_experts), dtype=np.int32)
    dual_masks = [0] * L

    if policy_name == "modulo_default":
        e_idx = np.arange(num_experts, dtype=np.int32)
        b_arr = e_idx % num_banks
        bank_map[:] = b_arr[None, :]
        for l in range(L):
            slots = [0] * num_banks
            for e in range(num_experts):
                b = int(bank_map[l, e])
                perm_id_map[l, e] = b * hw_stride + slots[b]
                slots[b] += 1
        return BankPlacementResult(
            policy_name, num_banks, bank_map, perm_id_map, has_shadow, shadow_bank_map, tuple(dual_masks)
        )

    if policy_name == "sequential_block":
        e_idx = np.arange(num_experts, dtype=np.int32)
        b_arr = np.minimum(num_banks - 1, e_idx // cap)
        bank_map[:] = b_arr[None, :]
        slots = [0] * num_banks
        for e in range(num_experts):
            b = int(b_arr[e])
            perm_id_map[0, e] = b * hw_stride + slots[b]
            slots[b] += 1
        if L > 1:
            perm_id_map[1:] = perm_id_map[0:1]
        return BankPlacementResult(
            policy_name, num_banks, bank_map, perm_id_map, has_shadow, shadow_bank_map, tuple(dual_masks)
        )

    if policy_name not in ("coact_graph_coloring", "po2_coact_graph_coloring"):
        raise ValueError(f"Unknown bank placement policy: {policy_name}")

    coact = _extract_calib_coactivation(
        top_ids, seq_start, seq_len, is_calib, num_experts=num_experts, window_w=window_w
    )
    eff_shadow_ratio = max(0.0, min(1.0, float(shadow_replication_ratio)))

    for l in range(L):
        mat = coact[l].copy()
        if pinned_mask is not None:
            cold = (~pinned_mask[l]).astype(np.float64)
            mat = mat * (cold[:, None] * cold[None, :])
        else:
            cold = np.ones(num_experts, dtype=np.float64)
        degrees = mat.sum(axis=1)
        order = np.argsort(-degrees, kind="mergesort")
        bank_members: list[list[int]] = [[] for _ in range(num_banks)]
        bank_conflict_vec = np.zeros((num_banks, num_experts), dtype=np.float64)
        for e in order:
            avail = [b for b in range(num_banks) if len(bank_members[b]) < cap]
            best_b = min(avail, key=lambda b: (bank_conflict_vec[b, e], len(bank_members[b]), b))
            bank_map[l, e] = best_b
            bank_members[best_b].append(int(e))
            bank_conflict_vec[best_b] += mat[e]

        # Build contiguous bit-packed permutation IDs matching ra_prism_ctrl.v popcount16 segments
        for b in range(num_banks):
            for pos, e in enumerate(bank_members[b]):
                perm_id_map[l, e] = b * hw_stride + pos

        # Power-of-Two (Po2) Secondary Shadow Bank Coloring for high-degree cold experts
        if eff_shadow_ratio > 0.0 and num_banks >= 2:
            cold_ids = [int(e) for e in order if cold[int(e)] > 0.5]
            n_shadow = min(len(cold_ids), int(round(eff_shadow_ratio * len(cold_ids))))
            if n_shadow > 0:
                shadow_cap = (n_shadow + num_banks - 1) // num_banks
                shadow_counts = [0] * num_banks
                shadow_conflict_vec = bank_conflict_vec.copy()
                layer_dual_mask = 0
                for e in cold_ids[:n_shadow]:
                    b1 = int(bank_map[l, e])
                    cand_b = [b for b in range(num_banks) if b != b1 and shadow_counts[b] < shadow_cap]
                    if not cand_b:
                        cand_b = [b for b in range(num_banks) if b != b1]
                    b2 = min(cand_b, key=lambda b: (shadow_conflict_vec[b, e], shadow_counts[b], b))
                    has_shadow[l, e] = True
                    shadow_bank_map[l, e] = b2
                    shadow_counts[b2] += 1
                    shadow_conflict_vec[b2] += mat[e]
                    layer_dual_mask |= (1 << (int(perm_id_map[l, e]) & 0xFF))
                dual_masks[l] = layer_dual_mask

    return BankPlacementResult(
        policy_name, num_banks, bank_map, perm_id_map, has_shadow, shadow_bank_map, tuple(dual_masks)
    )

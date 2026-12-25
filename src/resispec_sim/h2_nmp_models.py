"""H2-LLM (ISCA'25) 3D Hybrid-Bonding DRAM-NMP wrapper with bank-conflict serialization.

Wraps external/H2-LLM-ISCA-2025/dse/hardware.py, nmp_evaluator.py, npu_evaluator.py,
adding:
  1. Per-bank conflict serialization max_b sum_{e in bank b} lat(e, m_e).
  2. Explicit 3D-HB link + local DRAM bank + NMP PE MAC energy accounting
     (H2-LLM's NMPRoofline returns 0. for energy).
  3. Dense GDN/FullAttn + shared_expert + parallel/sequential lm_head evaluation.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
H2_DIR = PROJECT_ROOT / "external/H2-LLM-ISCA-2025"
if str(H2_DIR) not in sys.path:
    sys.path.insert(0, str(H2_DIR))

from dse.evaluator import evaluate_nmp_performance, evaluate_npu_performance  # noqa: E402
from dse.hardware import DataPrecision, Device  # noqa: E402
from dse.nmp_evaluator import NMPRoofline  # noqa: E402
from dse.npu_evaluator import NPURoofline  # noqa: E402

from .macro_models import DEFAULT_MODEL_SPEC, ModelArchSpec  # noqa: E402


@dataclass(frozen=True)
class NMPHardwareSpec:
    """3D Hybrid-Bonding DRAM-NMP specification aligned with H2-LLM (ISCA'25)."""

    nmp_channels: int = 16
    normal_channels: int = 4
    bank_num_per_channel: int = 16
    bank_max_capacity_mb: int = 256
    fpu_simd_width: int = 64
    fpu_num_per_pe: int = 1
    pe_frequency_mhz: int = 500
    pe_bandwidth_gbps: float = 12.8
    hb_bw_per_nmp_channel_gbps: float = 16.0
    hb_bw_per_normal_channel_gbps: float = 16.0
    npu_tops: float = 256.0  # Logic-die dense tensor/CIM aggregate capacity (TOPS @ INT4/MXFP4)
    # Energy constants (pJ) grounded in 3D-HB & DRAM-NMP literature:
    dram_internal_bank_pj_per_bit: float = 1.80  # local subarray -> NMP PE on logic die
    dram_external_io_pj_per_bit: float = 3.20    # normal off-die DRAM bank read to controller
    hb_3d_link_pj_per_bit: float = 0.88          # 3D Hybrid-Bonding vertical interconnect
    nmp_mac_pj: float = 0.45                     # NMP PE INT4/FP8 MAC energy
    # Dual-Mode GDN state traffic constants
    gdn_state_bits_per_layer_rw: int = 32 * 128 * 128 * 8 * 2  # ~1.0 MiB read+write if off-die


@dataclass(frozen=True)
class NMPEvalResult:
    latency_ns: float
    energy_pj: float
    cold_expert_count: int = 0
    max_bank_depth: int = 0
    mean_bank_depth: float = 0.0


class H2NMPEvaluator:
    """Evaluates cold MoE experts, dense projections, and lm_head on 3D-HB DRAM-NMP."""

    def __init__(self, spec: NMPHardwareSpec = NMPHardwareSpec(), element_size_bytes: float = 0.5) -> None:
        self.spec = spec
        self.element_size = element_size_bytes
        total_ch = spec.nmp_channels + spec.normal_channels
        self.device = Device.init_from_hardware_design_space(
            pe_precision=DataPrecision.INT4,
            total_channel_num=total_ch,
            bank_num_per_channel=spec.bank_num_per_channel,
            bank_max_capacity=spec.bank_max_capacity_mb,
            fpu_simd_width=spec.fpu_simd_width,
            nmp_channel_num=spec.nmp_channels,
            fpu_num_per_pe=spec.fpu_num_per_pe,
            pe_frequency=spec.pe_frequency_mhz,
            pe_bandwidth=spec.pe_bandwidth_gbps,
            input_global_buffer_size=64,
            output_global_buffer_size=64,
            weight_buffer_size=64,
        )
        self.nmp_roofline = NMPRoofline(
            element_size=element_size_bytes,
            bandwidth_per_nmp_channel=spec.hb_bw_per_nmp_channel_gbps,
        )
        self.npu_roofline = NPURoofline(
            element_size=element_size_bytes,
            npu_computation_capacity=spec.npu_tops,
            bandwidth_per_normal_channel=spec.hb_bw_per_normal_channel_gbps,
            bandwidth_per_nmp_channel=spec.hb_bw_per_nmp_channel_gbps,
        )
        self._single_expert_cache: Dict[Tuple[int, int, int, int], Tuple[float, float]] = {}
        self._stream_expert_cache: Dict[Tuple[int, int, int], Tuple[float, float]] = {}
        self._dense_cache: Dict[Tuple[str, bool, int, int, int], Tuple[float, float]] = {}
        self._lmhead_cache: Dict[Tuple[int, int, int], Tuple[float, float]] = {}

    def _nmp_op_lat_en(self, B_chan: int, M: int, N: int, K: int) -> Tuple[float, float]:
        """Single H2-LLM NMPRoofline call across B_chan NMP channels + explicit energy."""
        nmp_util_b = 1 if M <= 1 else (4 if M <= 8 else 16)
        self.nmp_roofline.set_utilization(nmp_util_b, self.device)
        lat_s, _ = evaluate_nmp_performance(
            self.nmp_roofline,
            B=1,
            M=M,
            N=N,
            K=K,
            nmp_channel_num=B_chan,
            device=self.device,
        )
        lat_ns = float(lat_s) * 1e9
        weight_bits = float(K * N * (8.0 * self.element_size))
        act_bits = float((M * K + M * N) * 16.0)  # BF16/FP8-scaled activations over 3D-HB link
        mac_ops = float(M * K * N)
        en_pj = (
            weight_bits * self.spec.dram_internal_bank_pj_per_bit
            + mac_ops * self.spec.nmp_mac_pj
            + act_bits * self.spec.hb_3d_link_pj_per_bit
        )
        return lat_ns, en_pj

    def single_bank_expert_cost(
        self,
        m_tok: int,
        arch: ModelArchSpec = DEFAULT_MODEL_SPEC,
    ) -> Tuple[float, float]:
        """Latency (ns) and energy (pJ) of one routed cold expert on 1 (fine-MoE) or striped (coarse-MoE) NMP bank(s)."""
        b_per_expert = (
            max(1, self.spec.nmp_channels // arch.num_experts)
            if 0 < arch.num_experts < self.spec.nmp_channels
            else 1
        )
        key = (b_per_expert, m_tok, arch.hidden_size, arch.moe_intermediate_size)
        if key in self._single_expert_cache:
            return self._single_expert_cache[key]
        lat_g, en_g = self._nmp_op_lat_en(b_per_expert, m_tok, arch.moe_intermediate_size, arch.hidden_size)
        lat_u, en_u = self._nmp_op_lat_en(b_per_expert, m_tok, arch.moe_intermediate_size, arch.hidden_size)
        lat_d, en_d = self._nmp_op_lat_en(b_per_expert, m_tok, arch.hidden_size, arch.moe_intermediate_size)
        res = (lat_g + lat_u + lat_d, en_g + en_u + en_d)
        self._single_expert_cache[key] = res
        return res

    def single_streamed_logic_expert_cost(
        self,
        m_tok: int,
        arch: ModelArchSpec = DEFAULT_MODEL_SPEC,
    ) -> Tuple[float, float]:
        """Latency (ns) and energy (pJ) of one cold expert streamed via dedicated 4 normal DRAM channels to Logic-Die NPU."""
        key = (m_tok, arch.hidden_size, arch.moe_intermediate_size)
        if key in self._stream_expert_cache:
            return self._stream_expert_cache[key]
        h = arch.hidden_size
        inter = arch.moe_intermediate_size
        tot_lat_ns = 0.0
        tot_en_pj = 0.0
        io_pj_per_bit = self.spec.dram_external_io_pj_per_bit + self.spec.hb_3d_link_pj_per_bit
        for N, K in ((inter, h), (inter, h), (h, inter)):
            # Strictly 0 NMP channels (only 4 normal channels = 64 GB/s peak) so NMP channels remain dedicated
            l_s, _ = evaluate_npu_performance(
                self.npu_roofline, 1, m_tok, N, K, 0, self.spec.normal_channels
            )
            w_bits = float(K * N * 4)
            mac_ops = float(m_tok * K * N)
            act_bits = float((m_tok * K + m_tok * N) * 16)
            tot_lat_ns += float(l_s) * 1e9
            tot_en_pj += w_bits * io_pj_per_bit + mac_ops * 0.22 + act_bits * 0.25
        res = (tot_lat_ns, tot_en_pj)
        self._stream_expert_cache[key] = res
        return res

    def eval_layer_cold_experts_banked(
        self,
        cold_expert_token_counts: Dict[int, int],
        expert_bank_map: np.ndarray,
        arch: ModelArchSpec = DEFAULT_MODEL_SPEC,
        has_shadow_row: Optional[np.ndarray] = None,
        shadow_bank_row: Optional[np.ndarray] = None,
        max_spill_experts: int = 0,
    ) -> NMPEvalResult:
        """Evaluate all cold experts activated in one layer considering bank conflicts, Po2 dispatch, & Logic-Die spillover.

        Step 1: Fixed-bank (single-homed) cold experts are assigned deterministically to primary bank b1.
        Step 2: Dual-homed (Po2 shadow-replicated) cold experts are watermarked (LPT order) onto argmin(b1, b2).
        Step 3: Up to max_spill_experts stragglers from argmax_b bank_lats are spilled over 4 normal channels
                to the Logic-Die NPU strictly when doing so decreases makespan = max(max(bank_lats), stream_lat).
        """
        if not cold_expert_token_counts:
            return NMPEvalResult(0.0, 0.0, 0, 0, 0.0)

        B_nmp = self.spec.nmp_channels
        bank_lats = np.zeros(B_nmp, dtype=np.float64)
        bank_cnts = np.zeros(B_nmp, dtype=np.int32)
        bank_items: List[List[Tuple[int, float, float, int]]] = [[] for _ in range(B_nmp)]
        tot_en = 0.0
        dual_items: List[Tuple[float, int, int, float]] = []

        for eid, m_tok_raw in cold_expert_token_counts.items():
            m_tok = int(m_tok_raw)
            lat_ns, en_pj = self.single_bank_expert_cost(m_tok, arch)
            b1 = int(expert_bank_map[eid]) % B_nmp
            if has_shadow_row is not None and shadow_bank_row is not None and bool(has_shadow_row[eid]):
                b2 = int(shadow_bank_row[eid]) % B_nmp
                if b2 != b1:
                    dual_items.append((lat_ns, int(eid), m_tok, en_pj))
                    continue
            bank_lats[b1] += lat_ns
            bank_cnts[b1] += 1
            bank_items[b1].append((int(eid), lat_ns, en_pj, m_tok))
            tot_en += en_pj

        if dual_items:
            dual_items.sort(key=lambda x: (-x[0], x[1]))
            for lat_ns, eid, m_tok, en_pj in dual_items:
                b1 = int(expert_bank_map[eid]) % B_nmp
                b2 = int(shadow_bank_row[eid]) % B_nmp
                c1 = (bank_lats[b1], bank_cnts[b1], b1)
                c2 = (bank_lats[b2], bank_cnts[b2], b2)
                best_b = b1 if c1 <= c2 else b2
                bank_lats[best_b] += lat_ns
                bank_cnts[best_b] += 1
                bank_items[best_b].append((eid, lat_ns, en_pj, m_tok))
                tot_en += en_pj

        stream_lat = 0.0
        spills_done = 0
        while max_spill_experts > 0 and spills_done < max_spill_experts:
            b_max = int(np.argmax(bank_lats))
            cur_makespan = max(float(bank_lats[b_max]), stream_lat)
            if not bank_items[b_max]:
                break
            # Pick expert on congested bank whose spill minimizes makespan (prefer lowest stream cost if tied)
            best_idx = -1
            best_new_mk = cur_makespan
            best_stream_cost = (0.0, 0.0)
            for idx_i, (_eid, nmp_l, _nmp_e, m_tok) in enumerate(bank_items[b_max]):
                st_l, st_e = self.single_streamed_logic_expert_cost(m_tok, arch)
                cand_bank_max = float(max(bank_lats[b_max] - nmp_l, float(np.max(np.delete(bank_lats, b_max))) if B_nmp > 1 else 0.0))
                cand_mk = max(cand_bank_max, stream_lat + st_l)
                if cand_mk + 1e-6 < best_new_mk:
                    best_new_mk = cand_mk
                    best_idx = idx_i
                    best_stream_cost = (st_l, st_e)
            if best_idx < 0:
                break
            _eid, nmp_l, nmp_e, _m_tok = bank_items[b_max].pop(best_idx)
            bank_lats[b_max] -= nmp_l
            bank_cnts[b_max] -= 1
            stream_lat += best_stream_cost[0]
            tot_en = tot_en - nmp_e + best_stream_cost[1]
            spills_done += 1

        makespan = max(float(np.max(bank_lats)), stream_lat)
        return NMPEvalResult(
            latency_ns=makespan,
            energy_pj=float(tot_en),
            cold_expert_count=len(cold_expert_token_counts),
            max_bank_depth=int(np.max(bank_cnts)),
            mean_bank_depth=float(np.mean(bank_cnts[bank_cnts > 0])) if np.any(bank_cnts > 0) else 0.0,
        )

    def eval_dense_target_layer(
        self,
        is_gdn: bool,
        batch_w: int,
        arch: ModelArchSpec = DEFAULT_MODEL_SPEC,
        context_len: int = 1024,
        use_onchip_kv_buffer: bool = False,
        onchip_kv_tokens_override: int = 0,
    ) -> Tuple[float, float]:
        """Evaluate non-routed target layer backbone (GDN/FullAttn + optional shared_expert) in H2-LLM hybrid mode."""
        eff_ctx = max(16, int(context_len))
        if use_onchip_kv_buffer and not is_gdn:
            if int(onchip_kv_tokens_override) > 0:
                onchip_kv_budget = int(onchip_kv_tokens_override)
            elif arch.num_gdn_layers == 0:
                onchip_kv_budget = int(arch.onchip_kv_tokens_capacity)
            else:
                onchip_kv_budget = 0
        else:
            onchip_kv_budget = 0
        key = (arch.name, is_gdn, batch_w, eff_ctx, onchip_kv_budget)
        if key in self._dense_cache:
            return self._dense_cache[key]

        B_nmp = self.spec.nmp_channels
        h = arch.hidden_size
        proj_shapes: List[Tuple[int, int, int]] = []
        if is_gdn:
            k_dim = arch.gdn_k_heads * arch.gdn_head_dim
            v_dim = arch.gdn_v_heads * arch.gdn_head_dim
            qkv_dim = 2 * k_dim + v_dim
            proj_shapes.extend([
                (batch_w, qkv_dim, h),
                (batch_w, v_dim, h),
                (batch_w, h, v_dim),
            ])
        else:
            q_proj_in = arch.attn_q_heads * arch.attn_head_dim
            q_proj_out = q_proj_in * (2 if arch.num_gdn_layers > 0 else 1)
            kv_proj_out = arch.attn_kv_heads * arch.attn_head_dim
            proj_shapes.extend([
                (batch_w, q_proj_out, h),
                (batch_w, kv_proj_out, h),
                (batch_w, kv_proj_out, h),
                (batch_w, h, q_proj_in),
            ])

        if arch.shared_intermediate_size > 0:
            s_inter = arch.shared_intermediate_size
            proj_shapes.extend([
                (batch_w, s_inter, h),
                (batch_w, s_inter, h),
                (batch_w, h, s_inter),
            ])

        tot_lat = 0.0
        tot_en = 0.0
        for M, N, K in proj_shapes:
            # Adaptive H2-LLM scheduling: compare NMP-NPU hybrid split vs Logic-Die CIM/NPU streaming
            l_nmp_full, e_nmp_full = self._nmp_op_lat_en(B_nmp, M, N, K)
            l_split_nmp, e_split_nmp = self._nmp_op_lat_en(B_nmp, M, math.ceil(N * 0.7), K)
            l_split_npu_s, _ = evaluate_npu_performance(
                self.npu_roofline, 1, M, math.ceil(N * 0.3), K,
                B_nmp, self.spec.normal_channels,
            )
            e_split_npu = float(K * math.ceil(N * 0.3) * 4) * (self.spec.dram_external_io_pj_per_bit + self.spec.hb_3d_link_pj_per_bit) * 0.5 + float(M * K * math.ceil(N * 0.3)) * 0.25
            l_split = max(l_split_nmp, float(l_split_npu_s) * 1e9)
            e_split = e_split_nmp + e_split_npu

            # Full Logic-Die execution (streams weights once over 3D-HB; dominates at larger batch M>=8)
            l_logic_s, _ = evaluate_npu_performance(
                self.npu_roofline, 1, M, N, K,
                B_nmp, self.spec.normal_channels,
            )
            l_logic = float(l_logic_s) * 1e9
            e_logic = float(K * N * 4) * (self.spec.dram_external_io_pj_per_bit + self.spec.hb_3d_link_pj_per_bit) + float(M * K * N) * 0.22 + float((M * K + M * N) * 16) * 0.25

            candidates = [(l_nmp_full, e_nmp_full), (l_split, e_split), (l_logic, e_logic)]
            best_l, best_e = min(candidates, key=lambda x: x[0])
            tot_lat += best_l
            tot_en += best_e

        # Inner sequence-scan compute + KV / GDN recurrent state traffic
        if is_gdn:
            v_heads = arch.gdn_v_heads
            d_gdn = arch.gdn_head_dim
            scan_lat_s, _ = evaluate_npu_performance(
                self.npu_roofline, v_heads, batch_w, d_gdn, d_gdn, B_nmp, self.spec.normal_channels
            )
            tot_lat += float(scan_lat_s) * 1e9
            tot_en += float(v_heads * batch_w * d_gdn * d_gdn) * 0.35
        else:
            qk_s, _ = evaluate_npu_performance(self.npu_roofline, arch.attn_q_heads, batch_w, eff_ctx, arch.attn_head_dim, B_nmp, self.spec.normal_channels)
            sv_s, _ = evaluate_npu_performance(self.npu_roofline, arch.attn_q_heads, batch_w, arch.attn_head_dim, eff_ctx, B_nmp, self.spec.normal_channels)
            attn_lat_ns = float(qk_s + sv_s) * 1e9
            onchip_toks = min(eff_ctx, onchip_kv_budget) if onchip_kv_budget > 0 else 0
            offchip_toks = max(0, eff_ctx - onchip_toks)
            bits_per_tok = 2.0 * float(arch.attn_kv_heads) * float(arch.attn_head_dim) * 8.0
            offchip_kv_bits = float(offchip_toks) * bits_per_tok
            onchip_kv_bits = float(onchip_toks) * bits_per_tok
            # Offloading KV window to 24 MiB on-die SRAM avoids HB DRAM fetch stalls for cached tokens
            if onchip_toks > 0:
                saved_hb_ns = min(0.75 * attn_lat_ns, (onchip_kv_bits / 8.0) / max(1e-9, B_nmp * self.spec.hb_bw_per_nmp_channel_gbps))
                attn_lat_ns = max(0.25 * attn_lat_ns, attn_lat_ns - saved_hb_ns)
            tot_lat += attn_lat_ns
            tot_en += (
                float(2 * arch.attn_q_heads * batch_w * eff_ctx * arch.attn_head_dim) * 0.35
                + offchip_kv_bits * (self.spec.dram_internal_bank_pj_per_bit + self.spec.hb_3d_link_pj_per_bit)
                + onchip_kv_bits * 0.15
            )

        self._dense_cache[key] = (tot_lat, tot_en)
        return tot_lat, tot_en

    def eval_lm_head(self, M_tok: int, arch: ModelArchSpec = DEFAULT_MODEL_SPEC) -> Tuple[float, float]:
        """Target/shared vocab lm_head (hidden_size -> vocab_size): adaptive NMP (small M) vs Logic-Die stream (wide M)."""
        key = (M_tok, arch.vocab_size, arch.hidden_size)
        if key in self._lmhead_cache:
            return self._lmhead_cache[key]
        l_nmp, e_nmp = self._nmp_op_lat_en(self.spec.nmp_channels, M_tok, arch.vocab_size, arch.hidden_size)
        l_npu_s, _ = evaluate_npu_performance(
            self.npu_roofline, 1, M_tok, arch.vocab_size, arch.hidden_size,
            self.spec.nmp_channels, self.spec.normal_channels,
        )
        l_npu = float(l_npu_s) * 1e9
        w_bits = float(arch.hidden_size * arch.vocab_size * 4)
        e_npu = w_bits * (self.spec.dram_external_io_pj_per_bit + self.spec.hb_3d_link_pj_per_bit) + float(M_tok * arch.hidden_size * arch.vocab_size) * 0.22
        res = (l_nmp, e_nmp) if l_nmp <= l_npu else (l_npu, e_npu)
        self._lmhead_cache[key] = res
        return res

    def eval_offchip_gdn_state_rollback(self, num_gdn_layers: int = 30) -> Tuple[float, float]:
        """Penalty when dual-mode on-chip GDN state checkpoint SRAM is absent and rollback touches off-die DRAM."""
        if num_gdn_layers <= 0:
            return 0.0, 0.0
        total_bits = float(num_gdn_layers * self.spec.gdn_state_bits_per_layer_rw)
        total_bw_gbps = self.spec.nmp_channels * self.spec.hb_bw_per_nmp_channel_gbps + self.spec.normal_channels * self.spec.hb_bw_per_normal_channel_gbps
        lat_ns = total_bits / (8.0 * total_bw_gbps)
        en_pj = total_bits * (self.spec.dram_external_io_pj_per_bit + self.spec.hb_3d_link_pj_per_bit)
        return lat_ns, en_pj

    def eval_gdn_partial_commit(
        self,
        num_gdn_layers: int,
        proposed_w: int,
        accepted_a: int,
        arch: ModelArchSpec = DEFAULT_MODEL_SPEC,
        mode: str = "deltalog_async",
        draft_overlap_ns: float = 0.0,
    ) -> Tuple[float, float]:
        """Exact GDN recurrent-state commit/rollback overhead for partial acceptance 1 <= a <= W.

        Modes:
          - 'offchip_dram': full 15 MiB DRAM checkpoint read+write when accepted_a < proposed_w.
          - 'active_shadow_24mb': v3.0 1-cycle swap ONLY supports a=0 or a=W; partial acceptance
            1 <= a < W stalls synchronously to recompute/replay `accepted_a` steps from round-start S_t.
          - 'deltalog_sync': logs compact rank-1 deltas and commits `accepted_a` outer-products serially.
          - 'deltalog_async': pipelines `accepted_a` rank-1 commits behind next DFlash draft pass.
        """
        if num_gdn_layers <= 0:
            return 0.0, 0.0
        w = max(1, int(proposed_w))
        a = max(1, min(w, int(accepted_a)))
        if mode == "offchip_dram":
            return self.eval_offchip_gdn_state_rollback(num_gdn_layers) if a < w else (0.0, 0.0)

        # On-chip GDN state SRAM vector engine: 256 GB/s internal SRAM BW + rank-1 outer product MACs
        v_heads = arch.gdn_v_heads
        d_gdn = arch.gdn_head_dim
        state_bytes_all = float(num_gdn_layers * v_heads * d_gdn * d_gdn)
        step_delta_bits = float(
            num_gdn_layers
            * ((arch.gdn_k_heads * d_gdn + v_heads * d_gdn) * 8 + v_heads * 32)
        )
        # Re-read + update contiguous GDN state inside 24 MiB banked state SRAM (~512 GB/s across 16 banks)
        sram_vec_bw_gbps = 512.0
        one_pass_io_ns = (2.0 * state_bytes_all) / sram_vec_bw_gbps
        # Rank-1 outer product updates across `a` accepted tokens share one coalesced read-modify-write per layer
        # Wait: active_shadow_24mb did NOT log delta_v during verify, so partial replay must re-read & advance
        # sequentially step-by-step across a accepted tokens!
        per_step_vec_ns = (state_bytes_all / sram_vec_bw_gbps) * 0.25 + (float(num_gdn_layers * v_heads * d_gdn * d_gdn) / (64.0e3))
        if mode == "active_shadow_24mb":
            if a == w:
                return 2.0, state_bytes_all * 8.0 * 0.05  # 1-cycle pointer swap
            replay_ns = one_pass_io_ns + float(a) * per_step_vec_ns
            replay_en = float(a) * (state_bytes_all * 8.0 * 0.12 + float(num_gdn_layers * v_heads * d_gdn * d_gdn) * 0.25)
            return replay_ns, replay_en

        # Delta-Log (sync or async): logs `w` compact rank-1 deltas + commits `a` coalesced rank-1 updates
        log_write_en = float(w) * step_delta_bits * 0.15
        if a == w:
            # Already updated final state in verify pass; zero replay needed
            return 2.0, log_write_en
        raw_commit_ns = 0.5 * one_pass_io_ns + float(a) * (per_step_vec_ns * 0.45)
        commit_en = log_write_en + state_bytes_all * 8.0 * 0.15 + float(a * num_gdn_layers * v_heads * d_gdn * d_gdn) * 0.22
        if mode == "deltalog_sync":
            return raw_commit_ns, commit_en
        if mode == "deltalog_async":
            residual_stall_ns = max(0.0, raw_commit_ns - max(0.0, float(draft_overlap_ns)))
            return residual_stall_ns, commit_en
        raise ValueError(f"Unknown GDN state commit mode: {mode}")

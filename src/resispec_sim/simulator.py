"""End-to-end Trace-Driven Architectural Simulator for ResiSpec-CIM and Baselines B1..B5.

Combines:
  - Real 40-layer x 256-expert top-8 MoE routing traces (Clover-35B-A3B, Qwen3.6-35B-A3B)
  - Real speculative acceptance histograms/statistics (Qwen4-35B-A3B 256 paired, Clover 2,063)
  - CIM-Tuner (evacim) SRAM-CIM timing & energy breakdown
  - H2-LLM (ISCA'25) 3D Hybrid-Bonding DRAM-NMP timing + explicit bank-conflict serialization
  - Bit-exact RTL RA-PRISM controller + Dual-Mode GDN State Checkpoint SRAM.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .h2_nmp_models import H2NMPEvaluator, NMPHardwareSpec
from .macro_models import (
    CIMSramEvaluator,
    CLOVER_35B_SPEC,
    DEFAULT_MODEL_SPEC,
    ModelArchSpec,
    QWEN3_30B_A3B_SPEC,
    QWEN36_35B_SPEC,
    QWEN4_35B_SPEC,
    logic_die_area_breakdown_mm2,
)
from .placement import (
    BankPlacementResult,
    PinningResult,
    fit_bank_placement,
    fit_pinning_policy,
)
from .ra_prism_scheduler import (
    AdaEDLScheduler,
    DSparkScheduler,
    EVICTThresholdScheduler,
    FinePRISMScheduler,
    RAPRISMConfig,
    RAPRISMHardwareController,
    StaticWScheduler,
    TIERS_8WAY,
    TIERS_DEFAULT,
    VanillaPRISMScheduler,
    bank_conflict_256_hw,
    encode_mask_256,
)


@dataclass
class SystemConfig:
    """Hardware & system configuration for an evaluated design point."""

    name: str = "ResiSpec-CIM"
    macro_key: str = "MXFP-CIM@ISSCC26"
    # On-die SRAM allocation
    hot_expert_sram_mb: float = 128.0
    iso_total_sram_mb: Optional[float] = None  # If set, remaining SRAM goes to hot experts
    draft_paradigm: str = "dflash2"           # "none", "dflash2", "dflash_6l", "clover_self_coreset", "mtp3", "mtp7", "mtp3_w8", "mtp7_w8"
    max_draft_w: int = 32                     # Model-native max draft block size (16 for DFlash-b16, 8 for DFlash2-b8, 32 for Clover Self-Spec)
    self_spec_coreset_mass: float = 0.90      # Cumulative probability mass for Clover block_coreset=0.9 self-drafting
    use_dual_mode_gdn_sram: bool = True
    sram_cim_parallel_tiles: int = 4          # Concurrent pinned expert engines on SRAM-CIM die
    # 3D Hybrid-Bonding NMP config
    nmp_channels: int = 16
    normal_channels: int = 4
    hb_bw_per_channel_gbps: float = 16.0
    context_len: int = 1024
    num_gdn_layers_override: Optional[int] = None
    # Placement & scheduler policies
    pinning_policy: str = "entropy_nonuniform"  # "none", "uniform_topk", "entropy_nonuniform", "lru_reload"
    bank_policy: str = "coact_graph_coloring"   # "modulo_default", "sequential_block", "coact_graph_coloring", "po2_coact_graph_coloring"
    shadow_replication_ratio: float = 0.0       # Po2 shadow bank replication ratio (e.g. 0.25)
    spill_budget: int = 0                       # Logic-Die NPU straggler spillover budget per layer (0..4)
    gdn_state_mode: str = "deltalog_async"      # "offchip_dram", "active_shadow_24mb", "deltalog_sync", "deltalog_async"
    gdn_state_dtype: str = "fp8"                # "fp8" (15+2.87+6.13=24 MiB) or "mxfp6" (11.25+2.87+9.88=24 MiB)
    enable_hybrid_kv_partition: bool = True     # Allocate freed 24 MiB GDN SRAM headroom to 10 FullAttn KV tokens
    scheduler_policy: str = "ra_prism_lat"      # "ar", "static", "adaedl", "evict", "dspark", "vanilla_prism_sync", "vanilla_prism_onchip", "fine_prism", "ra_prism_lat", "ra_prism_edp", "ra_prism_energy"
    static_width: int = 8
    tiers: Tuple[int, ...] = TIERS_DEFAULT
    probe_layers: Tuple[int, ...] = (0, 8, 15, 21)
    use_4layer_probe: bool = True
    probe_quant_mode: str = "w4a8"              # "w4a8", "fp16", "oracle", or "synthetic"
    probe_recall: float = 0.82                  # Fallback when .npz lacks real trained PyTorch probe tensors
    adaptive_draft_budget: bool = True          # Causal pre-draft block size selection vs always max_draft_w
    use_oracle_wl_prior: bool = False           # Strictly False by default (zero task-label leak)
    use_fp64_scheduler: bool = False            # False = bit-exact RTL fixed-point controller
    rtl_lr_shift: int = 10
    # Controller microarchitecture params (from 3-stage pipelined 8-way Yosys synthesis @ 500 MHz)
    ctrl_eval_latency_ns: float = 6.0
    ctrl_eval_energy_pj: float = 304.6649
    host_sync_penalty_ratio: float = 0.0188     # Measured GPU/host sync hook overhead across 2,063 prompts
    edp_energy_weight: float = 0.45
    seed: int = 2026

    def effective_hot_slots(self, arch: ModelArchSpec = DEFAULT_MODEL_SPEC) -> int:
        if self.pinning_policy == "none":
            return 0
        if self.iso_total_sram_mb is not None:
            draft_mb = arch.draft_sram_mb(self.draft_paradigm)
            state_mb = arch.gdn_state_mb_fp8_pair if self.use_dual_mode_gdn_sram else 0.0
            avail_mb = max(0.0, self.iso_total_sram_mb - draft_mb - state_mb)
            return int(math.floor(avail_mb / arch.expert_w4_mb))
        return int(math.floor(max(0.0, self.hot_expert_sram_mb) / arch.expert_w4_mb))


@dataclass
class SimulationResult:
    """Aggregated performance, energy, EDP, and MoE locality telemetry."""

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
    wasted_cold_experts_per_round: float
    mean_max_bank_depth: float
    energy_breakdown_mj: Dict[str, float] = field(default_factory=dict)
    per_seq_throughputs: List[float] = field(default_factory=list)
    per_seq_energy_mj_tok: List[float] = field(default_factory=list)
    per_seq_edp: List[float] = field(default_factory=list)
    per_seq_tokens: List[int] = field(default_factory=list)
    per_seq_lat_ms: List[float] = field(default_factory=list)
    per_seq_energy_total_mj: List[float] = field(default_factory=list)
    per_workload_tps: Dict[str, float] = field(default_factory=dict)
    selected_widths_hist: Dict[int, int] = field(default_factory=dict)
    per_workload_width_hist: Dict[str, Dict[int, int]] = field(default_factory=dict)
    lambda_q8_trace: List[int] = field(default_factory=list)
    mean_draft_coreset_experts_per_layer: float = 0.0
    area_mm2: float = 0.0
    area_efficiency_tps_per_mm2: float = 0.0
    spilled_cold_experts_per_layer_round: float = 0.0
    dual_homed_dispatches_per_round: float = 0.0


def _derive_workload_accept_probs(
    workloads: np.ndarray,
    consolidated: Optional[Dict[str, Any]],
    mode: str = "clover_exact",
) -> Dict[str, Dict[int, float]]:
    """Map workload -> {W: expected_accept_len} grounded in empirical benchmark measurements."""
    # Fallback / empirical defaults grounded in 2,063 Blackwell Clover exact & Qwen4 W4A8
    out: Dict[str, Dict[int, float]] = {}
    clover_exact = {
        "humaneval": {4: 3.45, 8: 6.72, 16: 12.80, 32: 17.31},
        "gsm8k": {4: 3.15, 8: 5.20, 16: 6.91, 32: 6.95},
        "math500": {4: 3.10, 8: 5.10, 16: 6.84, 32: 6.88},
        "math_500": {4: 3.10, 8: 5.10, 16: 6.84, 32: 6.88},
        "mtbench": {4: 2.68, 8: 4.15, 16: 5.28, 32: 5.39},
        "agent_code": {4: 3.30, 8: 6.10, 16: 10.60, 32: 14.20},
        "specbench": {4: 2.75, 8: 4.30, 16: 5.55, 32: 5.70},
        "realworldqa": {4: 2.45, 8: 3.60, 16: 4.10, 32: 4.20},
    }
    clover_thr = {
        "humaneval": {4: 3.72, 8: 7.45, 16: 14.85, 32: 26.20},
        "gsm8k": {4: 3.45, 8: 6.25, 16: 10.20, 32: 13.80},
        "math500": {4: 3.42, 8: 6.15, 16: 9.85, 32: 13.10},
        "mtbench": {4: 3.05, 8: 5.10, 16: 7.60, 32: 9.20},
        "agent_code": {4: 3.65, 8: 7.10, 16: 13.50, 32: 22.40},
        "specbench": {4: 3.12, 8: 5.35, 16: 8.10, 32: 9.80},
    }
    src = clover_thr if "thr" in mode else clover_exact
    if mode in ("qwen36_dflash_b16", "qwen3_30b_dflash_b16"):
        if consolidated is not None:
            key = "qwen36_dflash_b16_a100" if mode == "qwen36_dflash_b16" else "qwen3_dflash_b16_2063"
            summary = consolidated.get(key, {}).get("summary", {})
            # Grounded directly in measured block_size=16 empirical mean_accept_len per workload
            wl_fallbacks = {
                "humaneval": "humaneval",
                "math500": "math500",
                "math_500": "math500",
                "gsm8k": "gsm8k",
                "agent_code": "agent_code" if "agent_code" in summary else "humaneval",
                "mtbench": "mtbench" if "mtbench" in summary else "specbench",
                "specbench": "specbench" if "specbench" in summary else "mtbench",
                "realworldqa": "realworldqa" if "realworldqa" in summary else "mtbench",
            }
            for wl_target, wl_src in wl_fallbacks.items():
                if wl_src in summary and "mean_accept_len" in summary[wl_src]:
                    al16 = float(summary[wl_src]["mean_accept_len"])
                    p16 = _solve_trunc_geom_p(al16, 16)
                    src[wl_target] = {
                        4: round(sum(p16 ** j for j in range(4)), 4),
                        8: round(sum(p16 ** j for j in range(8)), 4),
                        16: round(al16, 4),
                        32: round(al16 + (p16 ** 15) * sum((0.75 * p16) ** j for j in range(1, 17)), 4),
                    }
    elif consolidated is not None and "clover_35b_2063" in consolidated:
        blk = consolidated["clover_35b_2063"].get("threshold_0.6" if "thr" in mode else "exact", {})
        w16 = blk.get("clover_2063_base_w16_thr" if "thr" in mode else "clover_2063_base_w16_exact", {}).get("summary", {})
        w32 = blk.get("clover_2063_prism_w32_thr" if "thr" in mode else "clover_2063_prism_w32_exact", {}).get("summary", {})
        for wl in ("humaneval", "gsm8k", "math500", "mtbench"):
            if wl in w16 and wl in w32:
                src[wl][16] = float(w16[wl]["mean_accept_len"])
                src[wl][32] = float(w32[wl]["mean_accept_len"])

    for wl in set(str(w) for w in workloads):
        if wl in src:
            out[wl] = dict(src[wl])
        else:
            out[wl] = {4: 2.95, 8: 4.95, 16: 7.05, 32: 7.55}
    return out


def _solve_trunc_geom_p(target_mean: float, w_max: int) -> float:
    """Solve sum_{k=0}^{w_max-1} p^k = target_mean exactly via bisection."""
    if w_max <= 1 or target_mean <= 1.0 + 1e-6:
        return 0.0
    if target_mean >= float(w_max) - 1e-6:
        return 0.9999
    lo, hi = 0.0, 0.9999
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if mid > 0.9999:
            val = float(w_max)
        else:
            val = (1.0 - (mid ** w_max)) / (1.0 - mid)
        if val < target_mean:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class ResiSpecSimulator:
    """Fast cached trace-driven simulator for ResiSpec-CIM and all baselines."""

    def __init__(
        self,
        arch: ModelArchSpec = DEFAULT_MODEL_SPEC,
        trace_path: Optional[Path] = None,
        consolidated_benchmarks: Optional[Dict[str, Any]] = None,
        dataset_label: str = "Clover-35B-A3B",
    ) -> None:
        self.arch = arch
        self.consolidated = consolidated_benchmarks
        self.dataset_label = dataset_label
        self._cim_eval_cache: Dict[Tuple[str, float], CIMSramEvaluator] = {}
        self._nmp_eval_cache: Dict[Tuple[int, int, float], H2NMPEvaluator] = {}
        self._placement_cache: Dict[Tuple[Any, ...], Tuple[PinningResult, BankPlacementResult]] = {}
        self.has_coupled_dflash: bool = False
        self.has_real_probes: bool = False
        self.draft_top1_probs: Optional[np.ndarray] = None
        self.draft_top12_margin: Optional[np.ndarray] = None
        self.true_accept_len_16: Optional[np.ndarray] = None
        self.valid_anchor: Optional[np.ndarray] = None
        self.trace_probe_layers: Optional[Tuple[int, ...]] = None
        self.probe_pred_top8_w4a8: Optional[np.ndarray] = None
        self.probe_pred_top8_fp16: Optional[np.ndarray] = None

        if trace_path is not None:
            self.load_trace(trace_path)
        else:
            self.loaded = False

    def load_trace(self, trace_path: Path) -> None:
        data = np.load(trace_path, allow_pickle=True)
        self.top8_ids = data["top8_ids"].astype(np.int32)
        if "top8_weights" in data:
            self.top8_weights = data["top8_weights"].astype(np.float32)
        else:
            self.top8_weights = np.full(self.top8_ids.shape, 1.0 / max(1, self.top8_ids.shape[-1]), dtype=np.float32)
        self.router_entropy = data["router_entropy"].astype(np.float32)
        self.seq_start = data["seq_start"].astype(np.int32)
        self.seq_len = data["seq_len"].astype(np.int32)
        self.prompt_len = data["prompt_len"].astype(np.int32)
        self.is_calib = data["is_calib"].astype(bool)
        self.token_is_calib = data["token_is_calib"].astype(bool)
        self.workload = np.array([str(x) for x in data["workload"]])
        self.num_layers = int(data["num_layers"][0])
        self.num_experts = int(data["num_experts"][0])
        if self.arch.num_gdn_layers <= 0:
            self.layer_is_gdn = np.zeros(self.num_layers, dtype=bool)
        else:
            self.layer_is_gdn = np.array([(l % 4) != 3 for l in range(self.num_layers)], dtype=bool)
        self.has_coupled_dflash = ("true_accept_len_16" in data) and ("draft_top1_probs" in data)
        if self.has_coupled_dflash:
            self.draft_top1_probs = data["draft_top1_probs"].astype(np.float32)
            self.draft_top12_margin = data["draft_top12_margin"].astype(np.float32) if "draft_top12_margin" in data else None
            self.true_accept_len_16 = data["true_accept_len_16"].astype(np.int32)
            self.valid_anchor = data["valid_anchor"].astype(bool)
        else:
            self.draft_top1_probs = None
            self.draft_top12_margin = None
            self.true_accept_len_16 = None
            self.valid_anchor = None

        self.has_real_probes = ("probe_pred_top8_w4a8" in data) and ("probe_layers" in data)
        if self.has_real_probes:
            self.trace_probe_layers = tuple(int(x) for x in data["probe_layers"].tolist())
            self.probe_pred_top8_w4a8 = data["probe_pred_top8_w4a8"].astype(np.int32)
            self.probe_pred_top8_fp16 = data["probe_pred_top8_fp16"].astype(np.int32) if "probe_pred_top8_fp16" in data else self.probe_pred_top8_w4a8
        else:
            self.trace_probe_layers = None
            self.probe_pred_top8_w4a8 = None
            self.probe_pred_top8_fp16 = None
        self.loaded = True

    def _get_cim_eval(self, macro_key: str, hb_bw_gbps: float, nmp_ch: int) -> CIMSramEvaluator:
        # Assume normal channels + HB link provide total offchip reload bw proportional to nmp/normal channels
        reload_bw = max(64.0, hb_bw_gbps * float(max(4, nmp_ch // 2)))
        key = (macro_key, reload_bw)
        if key not in self._cim_eval_cache:
            self._cim_eval_cache[key] = CIMSramEvaluator(
                macro_key=macro_key,
                bus_width_gbps=128.0,
                macro_row=8,
                macro_col=8,
                is_size_kb=256,
                os_size_kb=256,
                offchip_reload_bw_gbps=reload_bw,
            )
        return self._cim_eval_cache[key]

    def _get_nmp_eval(self, nmp_channels: int, normal_channels: int, hb_bw: float) -> H2NMPEvaluator:
        key = (nmp_channels, normal_channels, hb_bw)
        if key not in self._nmp_eval_cache:
            spec = NMPHardwareSpec(
                nmp_channels=nmp_channels,
                normal_channels=normal_channels,
                hb_bw_per_nmp_channel_gbps=hb_bw,
                hb_bw_per_normal_channel_gbps=hb_bw,
            )
            self._nmp_eval_cache[key] = H2NMPEvaluator(spec=spec)
        return self._nmp_eval_cache[key]

    def get_placement(
        self,
        cfg: SystemConfig,
        calib_seq_mask: Optional[np.ndarray] = None,
        calib_token_mask: Optional[np.ndarray] = None,
        entropy_alpha: float = 0.25,
    ) -> Tuple[PinningResult, BankPlacementResult]:
        slots = cfg.effective_hot_slots(self.arch)
        pin_pol = "none" if cfg.pinning_policy == "lru_reload" else cfg.pinning_policy
        seq_m = self.is_calib if calib_seq_mask is None else calib_seq_mask.astype(bool)
        tok_m = self.token_is_calib if calib_token_mask is None else calib_token_mask.astype(bool)
        key = (
            pin_pol,
            cfg.bank_policy,
            slots,
            cfg.nmp_channels,
            round(float(cfg.shadow_replication_ratio), 4),
            int(seq_m.sum()),
            int(tok_m.sum()),
            round(float(entropy_alpha), 4),
            hash(seq_m.tobytes()),
        )
        if key not in self._placement_cache:
            pin_res = fit_pinning_policy(
                self.top8_ids,
                tok_m,
                policy_name=pin_pol,
                total_slots_budget=slots,
                num_experts=self.num_experts,
                entropy_alpha=entropy_alpha,
            )
            bank_res = fit_bank_placement(
                self.top8_ids,
                self.seq_start,
                self.seq_len,
                seq_m,
                policy_name=cfg.bank_policy,
                num_banks=cfg.nmp_channels,
                num_experts=self.num_experts,
                window_w=16,
                pinned_mask=pin_res.pinned_mask,
                shadow_replication_ratio=cfg.shadow_replication_ratio,
            )
            self._placement_cache[key] = (pin_res, bank_res)
        return self._placement_cache[key]

    def _precompute_tables(
        self,
        cim_ev: CIMSramEvaluator,
        nmp_ev: H2NMPEvaluator,
        tiers: Tuple[int, ...],
        extra_widths: Tuple[int, ...] = (),
        context_len: int = 1024,
        num_gdn_layers_override: Optional[int] = None,
        use_onchip_kv_buffer: bool = False,
        onchip_kv_tokens_override: int = 0,
    ) -> Dict[str, Any]:
        """Precompute exact micro-op latency & energy lookup tables for speed."""
        max_w = max(max(tiers), max(extra_widths) if extra_widths else 1, 32)
        pin_lut = [cim_ev.eval_expert_pinned(m, self.arch) for m in range(max_w + 1)]
        reload_lut = [cim_ev.eval_expert_reload(m, self.arch) for m in range(max_w + 1)]
        nmp_single_lut = [nmp_ev.single_bank_expert_cost(m, self.arch) if m > 0 else (0.0, 0.0) for m in range(max_w + 1)]
        stream_single_lut = [nmp_ev.single_streamed_logic_expert_cost(m, self.arch) if m > 0 else (0.0, 0.0) for m in range(max_w + 1)]

        n_gdn = self.arch.num_gdn_layers if num_gdn_layers_override is None else int(num_gdn_layers_override)
        n_attn = max(0, self.num_layers - n_gdn)

        dense_lut: Dict[int, Tuple[float, float]] = {}
        lmhead_lut: Dict[int, Tuple[float, float]] = {}
        probe_lut: Dict[int, Tuple[float, float]] = {}
        for w in set(tiers) | set(extra_widths) | {1, 2, 3, 4, 6, 8, 10, 12, 16, 32}:
            gdn_l, gdn_e = nmp_ev.eval_dense_target_layer(True, w, self.arch, context_len=context_len, use_onchip_kv_buffer=False)
            att_l, att_e = nmp_ev.eval_dense_target_layer(
                False,
                w,
                self.arch,
                context_len=context_len,
                use_onchip_kv_buffer=use_onchip_kv_buffer,
                onchip_kv_tokens_override=onchip_kv_tokens_override,
            )
            dense_lut[w] = (
                n_gdn * gdn_l + n_attn * att_l,
                n_gdn * gdn_e + n_attn * att_e,
            )
            lmhead_lut[w] = nmp_ev.eval_lm_head(w, self.arch)
            probe_lut[w] = cim_ev.eval_probe_lookahead(w, 4, self.arch.hidden_size, self.arch)

        return {
            "n_gdn": n_gdn,
            "pin_lat": np.array([x[0] for x in pin_lut], dtype=np.float64),
            "pin_en": np.array([x[1] for x in pin_lut], dtype=np.float64),
            "reload_lat": np.array([x[0] for x in reload_lut], dtype=np.float64),
            "reload_en": np.array([x[1] for x in reload_lut], dtype=np.float64),
            "nmp_lat": np.array([x[0] for x in nmp_single_lut], dtype=np.float64),
            "nmp_en": np.array([x[1] for x in nmp_single_lut], dtype=np.float64),
            "stream_lat": np.array([x[0] for x in stream_single_lut], dtype=np.float64),
            "stream_en": np.array([x[1] for x in stream_single_lut], dtype=np.float64),
            "dense_lut": dense_lut,
            "lmhead_lut": lmhead_lut,
            "probe_lut": probe_lut,
            "gdn_offchip_rb": nmp_ev.eval_offchip_gdn_state_rollback(n_gdn),
        }

    def _eval_clover_self_coreset_draft(
        self,
        draft_ids: np.ndarray,
        draft_w: np.ndarray,
        pinned_mask: np.ndarray,
        not_pinned_mask: np.ndarray,
        bank_member_ids: np.ndarray,
        l_idx_3d: np.ndarray,
        layer_offsets: np.ndarray,
        clat_pad: np.ndarray,
        lut: Dict[str, Any],
        b_width: int,
        sram_tiles: int,
        coreset_mass: float = 0.90,
    ) -> Tuple[float, float, float]:
        """Honest 40-layer coreset=0.9 block-diffusion self-speculative drafting cost for Clover-35B."""
        L, E = self.num_layers, self.num_experts
        flat_idx = (layer_offsets + draft_ids).ravel()
        draft_mass = np.bincount(flat_idx, weights=draft_w.ravel(), minlength=L * E).reshape(L, E)
        draft_cnts = np.bincount(flat_idx, minlength=L * E).reshape(L, E)

        order = np.argsort(-draft_mass, axis=1, kind="mergesort")
        sorted_m = np.take_along_axis(draft_mass, order, axis=1)
        tot_m = np.maximum(1e-9, sorted_m.sum(axis=1, keepdims=True))
        cum_prev = np.concatenate([np.zeros((L, 1)), np.cumsum(sorted_m[:, :-1], axis=1)], axis=1) / tot_m
        keep_sorted = (cum_prev < coreset_mass) & (sorted_m > 0)
        keep_sorted[:, 0] = sorted_m[:, 0] > 0
        in_coreset = np.zeros((L, E), dtype=bool)
        np.put_along_axis(in_coreset, order, keep_sorted, axis=1)

        eff_cnts = np.where(in_coreset, np.maximum(1, draft_cnts), 0)
        hc = np.where(pinned_mask, eff_cnts, 0)
        cc = np.where(not_pinned_mask, eff_cnts, 0)
        hl = lut["pin_lat"][hc].sum(axis=1) / sram_tiles
        clat_pad[:, :E] = lut["nmp_lat"][cc]
        cl = clat_pad[l_idx_3d, bank_member_ids].sum(axis=2).max(axis=1)
        moe_l = float(np.maximum(hl, cl).sum())
        moe_e = float(lut["pin_en"][hc].sum() + lut["nmp_en"][cc].sum())

        dn_l, dn_e = lut["dense_lut"][b_width]
        lm_l, lm_e = lut["lmhead_lut"][b_width]
        return dn_l + lm_l + moe_l, dn_e + lm_e + moe_e, float(in_coreset.sum()) / float(L)

    @staticmethod
    def _pava_nondecreasing(y: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Pool-Adjacent-Violators isotonic non-decreasing regression for 16-bin confidence calibration."""
        blocks: List[List[float]] = []
        for yi, wi in zip(y, weights):
            blocks.append([float(yi) * float(wi), max(1e-9, float(wi)), 1.0])
            while len(blocks) >= 2:
                m_prev = blocks[-2][0] / blocks[-2][1]
                m_cur = blocks[-1][0] / blocks[-1][1]
                if m_prev > m_cur:
                    b_cur = blocks.pop()
                    blocks[-1][0] += b_cur[0]
                    blocks[-1][1] += b_cur[1]
                    blocks[-1][2] += b_cur[2]
                else:
                    break
        out = np.empty_like(y, dtype=np.float64)
        idx = 0
        for s_yw, s_w, cnt in blocks:
            val = s_yw / s_w
            c = int(round(cnt))
            out[idx : idx + c] = val
            idx += c
        return np.clip(out, 0.05, 0.992)

    def _fit_confidence_lut_pava(self, calib_seq_mask: np.ndarray) -> Optional[np.ndarray]:
        """Fit [2, 16] monotonic conditional continuation LUT strictly on calibration anchors."""
        if not self.has_coupled_dflash or self.draft_top1_probs is None or self.true_accept_len_16 is None or self.valid_anchor is None:
            return None
        g_succ = np.zeros(16, dtype=np.float64)
        g_tot = np.zeros(16, dtype=np.float64)
        b_succ = np.zeros((2, 16), dtype=np.float64)
        b_tot = np.zeros((2, 16), dtype=np.float64)
        for s_idx in np.where(calib_seq_mask)[0]:
            st = int(self.seq_start[s_idx])
            ln = int(self.seq_len[s_idx])
            plen = min(int(self.prompt_len[s_idx]), max(0, ln - 1))
            for pos in range(plen, ln - 1):
                t = st + pos
                if not self.valid_anchor[t]:
                    continue
                rem_j = min(15, (ln - 1) - pos)
                ak = int(self.true_accept_len_16[t])
                probs = self.draft_top1_probs[t]
                n_trials = min(rem_j, ak)
                for j in range(n_trials):
                    bin_id = min(15, max(0, int(float(probs[j]) * 16.0)))
                    ok = 1.0 if ak >= j + 2 else 0.0
                    bkt = 0 if j < 6 else 1
                    g_succ[bin_id] += ok
                    g_tot[bin_id] += 1.0
                    b_succ[bkt, bin_id] += ok
                    b_tot[bkt, bin_id] += 1.0
        g_raw = (g_succ + 0.5) / (g_tot + 1.0)
        g_pava = self._pava_nondecreasing(g_raw, np.maximum(1.0, g_tot))
        out = np.zeros((2, 16), dtype=np.float64)
        for bkt in (0, 1):
            # Shrink sparsely populated buckets toward monotonic global curve
            raw = (b_succ[bkt] + 4.0 * g_pava) / (b_tot[bkt] + 4.0)
            out[bkt] = self._pava_nondecreasing(raw, np.maximum(1.0, b_tot[bkt] + 4.0))
        return out

    @staticmethod
    def _expected_al_from_probs(probs_15: np.ndarray, tiers: Tuple[int, ...], conf_lut: np.ndarray) -> Dict[int, float]:
        max_t = min(16, max(tiers))
        exps = [0.0] * (max(max_t, 16) + 1)
        exps[1] = 1.0
        surv = 1.0
        n_p = len(probs_15)
        for k_s in range(2, max_t + 1):
            j = k_s - 2
            if j < n_p:
                bkt = 0 if j < 6 else 1
                b_idx = min(15, max(0, int(float(probs_15[j]) * 16.0)))
                surv *= float(conf_lut[bkt, b_idx])
            else:
                surv *= 0.5
            exps[k_s] = exps[k_s - 1] + surv
        return {w_t: float(exps[min(w_t, max_t)]) for w_t in tiers}

    @staticmethod
    def _apply_probe_recall(
        eids: np.ndarray,
        layer_idx: int,
        recall: float,
        num_experts: int,
        rng_probe: np.random.Generator,
    ) -> np.ndarray:
        """Model imperfect distilled linear probe prediction from external draft intermediate states."""
        if recall >= 0.9999 or layer_idx == 0 or eids.size == 0:
            return eids
        keep = rng_probe.random(eids.size) < recall
        n_miss = int((~keep).sum())
        if n_miss == 0:
            return eids
        kept = eids[keep]
        repl = rng_probe.integers(0, num_experts, size=n_miss, dtype=np.int32)
        return np.unique(np.concatenate([kept, repl]))

    def _lookup_probe_experts(
        self,
        anchor_tok_idx: int,
        st: int,
        pos: int,
        w_t: int,
        w_end: int,
        layer_idx: int,
        probe_slot_map: Dict[int, int],
        cfg: SystemConfig,
        eff_recall: float,
        rng_probe: np.random.Generator,
    ) -> np.ndarray:
        """Return predicted active experts on [pos, w_end) from real W4A8/FP16 probes or fallback."""
        q_mode = cfg.probe_quant_mode
        if (
            self.has_real_probes
            and q_mode in ("w4a8", "fp16")
            and layer_idx in probe_slot_map
            and self.valid_anchor is not None
            and self.valid_anchor[anchor_tok_idx]
        ):
            pi = probe_slot_map[layer_idx]
            arr = self.probe_pred_top8_fp16 if q_mode == "fp16" else self.probe_pred_top8_w4a8
            span = max(1, min(arr.shape[1], w_end - pos))
            # Slot j=0 is exact anchor router output; slots j=1..span-1 are predicted draft-step experts
            anc_e = self.top8_ids[anchor_tok_idx, layer_idx, :]
            if span <= 1:
                return np.unique(anc_e)
            pred_e = arr[anchor_tok_idx, 1:span, pi, :].ravel()
            return np.unique(np.concatenate([anc_e, pred_e]))
        gt_e = np.unique(self.top8_ids[st + pos : st + w_end, layer_idx, :])
        if q_mode == "oracle":
            return gt_e
        return self._apply_probe_recall(gt_e, layer_idx, eff_recall, self.num_experts, rng_probe)

    def _calibrate_ra_prism_costs(
        self,
        cfg: SystemConfig,
        lut: Dict[str, Any],
        pin_res: PinningResult,
        bank_res: BankPlacementResult,
        wl_accepts: Dict[str, Dict[int, float]],
        calib_seq_mask: np.ndarray,
        conf_lut: Optional[np.ndarray] = None,
    ) -> Tuple[int, int, int, int, int, Tuple[int, ...], Dict[int, Tuple[float, float, float]], Tuple[float, float, Dict[int, float], float]]:
        """Fit unbiased D_calib residual costs, initial lambda_q8, and causal block-diffusion priors strictly on D_calib."""
        cim_ev = self._get_cim_eval(cfg.macro_key, cfg.hb_bw_per_channel_gbps, cfg.nmp_channels)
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

        # Strictly calibration-only acceptance estimates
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
        mask256_all = (1 << 256) - 1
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

        predraft_lat_u: Dict[int, float] = {}
        predraft_en_u: Dict[int, float] = {}
        lat_u_means: Dict[int, float] = {}
        en_u_means: Dict[int, float] = {}
        cold_means: Dict[int, float] = {}
        conf_means: Dict[int, float] = {}

        # Calibration-only effective GDN state commit overhead per round (keeps RA-PRISM fixed-round overhead exact)
        eff_n_gdn_cal = self.arch.num_gdn_layers if cfg.num_gdn_layers_override is None else int(cfg.num_gdn_layers_override)
        eff_gdn_mode_cal = "offchip_dram" if not cfg.use_dual_mode_gdn_sram else cfg.gdn_state_mode
        nmp_ev_cal = self._get_nmp_eval(cfg.nmp_channels, cfg.normal_channels, cfg.hb_bw_per_channel_gbps)

        for w in tiers:
            dn_l, dn_e = lut["dense_lut"][w]
            lm_l, lm_e = lut["lmhead_lut"][w]
            exp_a_cal = max(1, min(w, int(round(mean_al8 * min(1.0, w / 8.0)))))
            ov_cal = cim_ev.eval_draft_forward(cfg.draft_paradigm, w, self.arch)[0] if (is_ext_bd and eff_gdn_mode_cal == "deltalog_async") else 0.0
            gdn_cal_l, gdn_cal_e = nmp_ev_cal.eval_gdn_partial_commit(
                eff_n_gdn_cal, max(1, w), exp_a_cal, self.arch, mode=eff_gdn_mode_cal, draft_overlap_ns=ov_cal
            ) if (eff_n_gdn_cal > 0 and (exp_a_cal < w or (eff_gdn_mode_cal in ("deltalog_sync", "deltalog_async") and w > 1))) else (0.0, 0.0)
            lu_vals: List[float] = []
            eu_vals: List[float] = []
            dr_l_vals: List[float] = []
            dr_e_vals: List[float] = []
            cs_vals: List[float] = []
            ds_vals: List[float] = []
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
                d_l, d_e = cim_ev.eval_draft_forward(cfg.draft_paradigm, w, self.arch)
                pr_l, pr_e = lut["probe_lut"][w]
                if self.has_coupled_dflash:
                    # With real DFlash-b16, drafting W tokens runs draft_body(W) + draft_lmhead(W) + probe(W)
                    dlm_l, dlm_e = lut["lmhead_lut"][w]
                    d_l += dlm_l
                    d_e += dlm_e
                predraft_lat_u[w] = (d_l + pr_l) / 1000.0 / lat_unit_us
                predraft_en_u[w] = (d_e + pr_e) / 1e6 / en_unit_uj
            elif is_self_bd:
                predraft_lat_u[w] = float(np.mean(dr_l_vals)) if dr_l_vals else (dn_l + lm_l) / 1000.0 / lat_unit_us
                predraft_en_u[w] = float(np.mean(dr_e_vals)) if dr_e_vals else (dn_e + lm_e) / 1e6 / en_unit_uj
            else:
                predraft_lat_u[w] = 0.0
                predraft_en_u[w] = 0.0

            if lu_vals:
                lat_u_means[w] = float(np.mean(lu_vals))
                en_u_means[w] = float(np.mean(eu_vals))
                cold_means[w] = float(np.mean(cs_vals))
                conf_means[w] = float(np.mean(ds_vals))
            else:
                lat_u_means[w] = (dn_l + lm_mult * lm_l) / 1000.0 / lat_unit_us
                en_u_means[w] = (dn_e + lm_mult * lm_e) / 1e6 / en_unit_uj
                cold_means[w] = 0.0
                conf_means[w] = 0.0

        flat_lat_costs = {w: lat_u_means[w] + predraft_lat_u[w] for w in tiers}
        ref_w = 8 if 8 in tiers else tiers[len(tiers) // 2]
        vp_lam_init = mean_al8 / max(1.0, flat_lat_costs[ref_w])

        if cfg.scheduler_policy == "ra_prism_energy":
            c_hot, c_cold, c_conf, rew_scale = 0, 1, 0, 8
            base_costs = tuple(max(1, min(60000, int(round(en_u_means[w] - c_cold * cold_means[w])))) for w in tiers)
            predraft_cost_units = predraft_en_u
        elif cfg.scheduler_policy == "ra_prism_edp":
            c_hot, c_cold, c_conf, rew_scale = 0, 1, 4, 14
            base_costs = tuple(
                max(1, min(60000, int(round(1.0 * lat_u_means[w] + 1.0 * en_u_means[w] - c_cold * cold_means[w] - c_conf * conf_means[w]))))
                for w in tiers
            )
            predraft_cost_units = {w: 1.0 * predraft_lat_u[w] + 1.0 * predraft_en_u[w] for w in tiers}
        else:  # ra_prism_lat
            c_hot, c_cold, c_conf, rew_scale = 0, 0, 4, 8
            base_costs = tuple(max(1, min(60000, int(round(lat_u_means[w] - c_conf * conf_means[w])))) for w in tiers)
            predraft_cost_units = predraft_lat_u

        ref_idx = list(tiers).index(ref_w)
        mean_c_ref = float(base_costs[ref_idx]) + cold_means[ref_w] * c_cold + conf_means[ref_w] * c_conf + predraft_cost_units[ref_w]
        lam_init_q8 = max(4, min(255, int(round((rew_scale * mean_al8 / max(1.0, mean_c_ref)) * 256.0))))

        calib_tier_summary = {
            w: (cold_means[w], conf_means[w], predraft_cost_units[w]) for w in tiers
        }
        return c_hot, c_cold, c_conf, lam_init_q8, rew_scale, base_costs, calib_tier_summary, (calib_base_p, calib_dp4, flat_lat_costs, vp_lam_init)

    @staticmethod
    def _hw_cold_and_eff_depth(
        req_mask: int,
        pinned_mask: int,
        dual_homed_mask: int,
        spill_budget: int,
    ) -> Tuple[int, int]:
        mask256 = (1 << 256) - 1
        cold = req_mask & (~pinned_mask & mask256)
        single_c, max_s_d = bank_conflict_256_hw(cold & (~dual_homed_mask & mask256))
        dual_c, _ = bank_conflict_256_hw(cold & dual_homed_mask)
        cold_raw = single_c + dual_c
        if cold_raw == 0:
            return 0, 0
        ceil_d16 = (cold_raw + 15) >> 4
        po2_d = max(max_s_d, ceil_d16)
        eff_d = max(1, po2_d - spill_budget) if spill_budget > 0 else po2_d
        return cold_raw, eff_d

    @staticmethod
    def _eval_cold_po2_spill_fast(
        cold_counts: np.ndarray,
        hot_lats_l: np.ndarray,
        bank_map: np.ndarray,
        has_shadow: Optional[np.ndarray],
        shadow_bank_map: Optional[np.ndarray],
        nmp_lat_lut: np.ndarray,
        nmp_en_lut: np.ndarray,
        stream_lat_lut: np.ndarray,
        stream_en_lut: np.ndarray,
        B_nmp: int,
        spill_budget: int,
    ) -> Tuple[float, float, int, int]:
        """Fast sparse equivalent of H2NMPEvaluator.eval_layer_cold_experts_banked with Po2 & Logic-Die Spillover."""
        L = cold_counts.shape[0]
        tot_lat = 0.0
        tot_en = 0.0
        sum_depth = 0
        tot_spills = 0
        for l in range(L):
            nz = np.flatnonzero(cold_counts[l])
            if nz.size == 0:
                tot_lat += float(hot_lats_l[l])
                continue
            b_lats = [0.0] * B_nmp
            b_cnts = [0] * B_nmp
            b_items: List[List[Tuple[int, float, float, int]]] = [[] for _ in range(B_nmp)]
            dual_items: List[Tuple[float, int, int, float]] = []
            hs_l = has_shadow[l] if has_shadow is not None else None
            sb_l = shadow_bank_map[l] if shadow_bank_map is not None else None
            bm_l = bank_map[l]
            for eid_np in nz:
                eid = int(eid_np)
                m = int(cold_counts[l, eid])
                nl = float(nmp_lat_lut[m])
                ne = float(nmp_en_lut[m])
                b1 = int(bm_l[eid]) % B_nmp
                if hs_l is not None and sb_l is not None and bool(hs_l[eid]):
                    b2 = int(sb_l[eid]) % B_nmp
                    if b2 != b1:
                        dual_items.append((nl, eid, m, ne))
                        continue
                b_lats[b1] += nl
                b_cnts[b1] += 1
                b_items[b1].append((eid, nl, ne, m))
                tot_en += ne
            if dual_items:
                dual_items.sort(key=lambda x: (-x[0], x[1]))
                for nl, eid, m, ne in dual_items:
                    b1 = int(bm_l[eid]) % B_nmp
                    b2 = int(sb_l[eid]) % B_nmp
                    best_b = b1 if (b_lats[b1], b_cnts[b1], b1) <= (b_lats[b2], b_cnts[b2], b2) else b2
                    b_lats[best_b] += nl
                    b_cnts[best_b] += 1
                    b_items[best_b].append((eid, nl, ne, m))
                    tot_en += ne
            stream_lat = 0.0
            spills = 0
            while spill_budget > 0 and spills < spill_budget:
                b_max = max(range(B_nmp), key=lambda b: b_lats[b])
                cur_mk = max(b_lats[b_max], stream_lat)
                if not b_items[b_max]:
                    break
                other_max = max((b_lats[b] for b in range(B_nmp) if b != b_max), default=0.0)
                best_idx = -1
                best_mk = cur_mk
                best_st = (0.0, 0.0)
                for idx_i, (_eid, nl, _ne, m) in enumerate(b_items[b_max]):
                    stl = float(stream_lat_lut[m])
                    ste = float(stream_en_lut[m])
                    cand_mk = max(b_lats[b_max] - nl, other_max, stream_lat + stl)
                    if cand_mk + 1e-6 < best_mk:
                        best_mk = cand_mk
                        best_idx = idx_i
                        best_st = (stl, ste)
                if best_idx < 0:
                    break
                _eid, nl, ne, _m = b_items[b_max].pop(best_idx)
                b_lats[b_max] -= nl
                b_cnts[b_max] -= 1
                stream_lat += best_st[0]
                tot_en = tot_en - ne + best_st[1]
                spills += 1
            tot_spills += spills
            tot_lat += max(float(hot_lats_l[l]), max(b_lats), stream_lat)
            sum_depth += max(b_cnts)
        return tot_lat, tot_en, sum_depth, tot_spills

    def evaluate(
        self,
        cfg: SystemConfig,
        accept_mode: str = "clover_exact",
        eval_calib_instead_of_test: bool = False,
        accept_override_fn: Optional[Any] = None,
        calib_seq_mask: Optional[np.ndarray] = None,
        eval_seq_mask: Optional[np.ndarray] = None,
        entropy_alpha: float = 0.25,
    ) -> SimulationResult:
        """Run full causal trace-driven simulation over held-out test sequences."""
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
        sram_part = self.arch.deltalog_sram_breakdown(block_w=max(16, cfg.max_draft_w), state_dtype=cfg.gdn_state_dtype)
        if (
            eff_n_gdn > 0
            and cfg.use_dual_mode_gdn_sram
            and cfg.enable_hybrid_kv_partition
            and eff_gdn_mode in ("deltalog_sync", "deltalog_async")
        ):
            onchip_kv_override = int(sram_part["hybrid_kv_tokens"])
        else:
            onchip_kv_override = 0

        lut = self._precompute_tables(
            cim_ev,
            nmp_ev,
            cfg.tiers,
            (cfg.static_width,),
            context_len=cfg.context_len,
            num_gdn_layers_override=cfg.num_gdn_layers_override,
            use_onchip_kv_buffer=cfg.use_dual_mode_gdn_sram,
            onchip_kv_tokens_override=onchip_kv_override,
        )
        eff_n_gdn = int(lut["n_gdn"])
        wl_accepts = _derive_workload_accept_probs(self.workload, self.consolidated, mode=accept_mode)
        conf_lut = self._fit_confidence_lut_pava(cal_seq_m)

        rng = np.random.Generator(np.random.PCG64(cfg.seed))
        rng_probe = np.random.Generator(np.random.PCG64(cfg.seed + 99991))
        is_ext_bd = cfg.draft_paradigm in ("dflash2", "dflash_6l")
        is_self_bd = cfg.draft_paradigm == "clover_self_coreset"
        eff_recall = 1.0 if is_self_bd else float(cfg.probe_recall)
        max_w_cap = min(cfg.max_draft_w, max(cfg.tiers))
        eval_seq_ids = np.where(target_mask)[0]

        pinned_mask = pin_res.pinned_mask            # [L, E] bool
        bank_map = bank_res.bank_map                 # [L, E] int32
        perm_id_map = bank_res.perm_id_map           # [L, E] int32
        has_shadow = bank_res.has_shadow_bank
        shadow_bank_map = bank_res.shadow_bank_map
        use_po2_or_spill = (has_shadow is not None and bool(has_shadow.any())) or (cfg.spill_budget > 0)
        B_nmp = cfg.nmp_channels
        L = self.num_layers
        mask256_all = (1 << 256) - 1

        raw_probes = cfg.probe_layers if cfg.use_4layer_probe else (0,)
        if self.has_real_probes and self.trace_probe_layers is not None and cfg.probe_quant_mode in ("w4a8", "fp16"):
            raw_probes = self.trace_probe_layers if cfg.use_4layer_probe else (self.trace_probe_layers[0],)
        probe_layers = tuple(pl for pl in raw_probes if pl < L) or (0,)
        probe_slot_map = {pl: idx for idx, pl in enumerate(self.trace_probe_layers or ())}
        prim_l = probe_layers[1] if (len(probe_layers) > 1 and cfg.use_4layer_probe and pinned_mask[probe_layers[1]].any()) else probe_layers[0]
        comp_layers = [pl for pl in probe_layers if pl != prim_l]

        prim_pinned_mask_256 = encode_mask_256(np.where(pinned_mask[prim_l])[0], perm_id_map[prim_l])
        comp_pinned_masks = [
            encode_mask_256(np.where(pinned_mask[cl])[0], perm_id_map[cl]) for cl in comp_layers
        ]
        prim_dual_mask_256 = int(bank_res.dual_homed_perm_mask[prim_l]) if bank_res.dual_homed_perm_mask is not None else 0
        comp_dual_masks = [
            int(bank_res.dual_homed_perm_mask[cl]) if bank_res.dual_homed_perm_mask is not None else 0
            for cl in comp_layers
        ]

        c_hot, c_cold, c_conf, lam_init_q8, rew_scale, base_costs, calib_tier_summary, (calib_base_p, calib_dp4, flat_tier_costs, vp_lam_init) = self._calibrate_ra_prism_costs(
            cfg, lut, pin_res, bank_res, wl_accepts, cal_seq_m, conf_lut=conf_lut
        )

        # Draft fixed cost cache (full draft body+lm_head for baselines vs on-chip body only for pre-lm_head RA-PRISM)
        draft_cost_lut: Dict[int, Tuple[float, float]] = {}
        draft_body_lut: Dict[int, Tuple[float, float]] = {}
        for w in set(cfg.tiers) | {1, cfg.static_width}:
            if cfg.draft_paradigm in ("none", "clover_self_coreset"):
                draft_cost_lut[w] = (0.0, 0.0)
                draft_body_lut[w] = (0.0, 0.0)
            elif is_ext_bd:
                d_l, d_e = cim_ev.eval_draft_forward(cfg.draft_paradigm, w, self.arch)
                lm_l, lm_e = lut["lmhead_lut"][w]
                draft_body_lut[w] = (d_l, d_e)
                draft_cost_lut[w] = (d_l + lm_l, d_e + lm_e)
            else:
                k_step = 3 if "3" in cfg.draft_paradigm else 7
                d_l, d_e = cim_ev.eval_draft_forward(cfg.draft_paradigm, k_step, self.arch)
                lm1_l, lm1_e = lut["lmhead_lut"][1]
                draft_body_lut[w] = (d_l + k_step * lm1_l, d_e + k_step * lm1_e)
                draft_cost_lut[w] = (d_l + k_step * lm1_l, d_e + k_step * lm1_e)

        # Scheduler setup
        sched_type = cfg.scheduler_policy
        ctrl_hw = RAPRISMHardwareController(lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift)
        fp64_lam = float(lam_init_q8) / 256.0
        fp64_lr = 1.0 / float(1 << cfg.rtl_lr_shift)
        adaedl = AdaEDLScheduler()
        evict = EVICTThresholdScheduler()
        dspark = DSparkScheduler()
        vprism_sync = VanillaPRISMScheduler(cfg.tiers, host_sync_overhead=True, lr=0.015)
        vprism_onchip = VanillaPRISMScheduler(cfg.tiers, host_sync_overhead=False, lr=0.015)
        fine_prism = FinePRISMScheduler(cfg.tiers, lr=0.015)
        static_s = StaticWScheduler(cfg.static_width)

        is_lru_reload = cfg.pinning_policy == "lru_reload"
        per_layer_k_budget = max(1, cfg.effective_hot_slots(self.arch) // L) if is_lru_reload else 0
        lru_caches: List[OrderedDict[int, None]] = [OrderedDict() for _ in range(L)]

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
        sum_wasted_cold_exp_layers = 0
        sum_max_bank_depth = 0
        sum_spilled_exp_layers = 0
        sum_dual_homed_dispatches = 0
        count_layer_evals = 0
        sum_coreset_exp_layers = 0.0
        count_coreset_rounds = 0
        gdn_commit_cache: Dict[Tuple[int, int, float], Tuple[float, float]] = {}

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

        pin_lat_lut = lut["pin_lat"]
        pin_en_lut = lut["pin_en"]
        reload_lat_lut = lut["reload_lat"]
        reload_en_lut = lut["reload_en"]
        nmp_lat_lut = lut["nmp_lat"]
        nmp_en_lut = lut["nmp_en"]
        rb_lat_ns, rb_en_pj = lut["gdn_offchip_rb"]

        layer_offsets = (np.arange(L, dtype=np.int32) * self.num_experts)[None, :, None]
        cap = max(int(np.bincount(bank_map[l], minlength=B_nmp).max()) for l in range(L))
        bank_member_ids = np.full((L, B_nmp, cap), self.num_experts, dtype=np.int32)
        for l in range(L):
            for b in range(B_nmp):
                members = np.where(bank_map[l] == b)[0]
                bank_member_ids[l, b, : len(members)] = members
        l_idx_3d = np.arange(L, dtype=np.int32)[:, None, None]
        cold_lats_pad = np.zeros((L, self.num_experts + 1), dtype=np.float64)
        cold_act_pad = np.zeros((L, self.num_experts + 1), dtype=np.int32)
        not_pinned_mask = ~pinned_mask
        calib_med_ent0 = float(np.median(self.router_entropy[cal_tok_m, 0]))
        calib_std_ent0 = max(0.05, float(np.std(self.router_entropy[cal_tok_m, 0])))

        # Causal Beta prior + coherence tracker (zero task labels)
        beta_decay = 0.85
        is_ra_prism = sched_type in ("ra_prism_lat", "ra_prism_edp", "ra_prism_energy")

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
            comp_len = ln - plen
            if comp_len <= 0:
                continue

            ctrl_hw.reset(lam_init_q8)
            fp64_lam = float(lam_init_q8) / 256.0
            fp64_lr = 1.0 / float(1 << cfg.rtl_lr_shift)
            vprism_sync.lam = vp_lam_init
            vprism_onchip.lam = vp_lam_init
            fine_prism.lam = vp_lam_init
            s_succ_ema = 0.0
            t_trial_ema = 0.0
            streak8 = 0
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

                # Step 1 (Causal Pre-Draft Decision): Beta posterior + coherence regime (zero label leak)
                p_causal = float(np.clip((6.0 * calib_base_p + s_succ_ema) / (6.0 + t_trial_ema) + 0.015 * ent_z_prev, 0.45, 0.985))
                if cfg.use_oracle_wl_prior:
                    exp_map_prior = {
                        w_t: float(min(w_t, max(1.0, wl_accepts[wl].get(w_t, 5.0) * ent_factor_prev)))
                        for w_t in cfg.tiers
                    }
                else:
                    exp_map_prior = {
                        w_t: _nonstat_expected_al(w_t, p_causal, hi_regime)
                        for w_t in cfg.tiers
                    }

                lam_cur = fp64_lam if cfg.use_fp64_scheduler else (float(ctrl_hw.lambda_q8) / 256.0)
                min_b = 4 if self.has_coupled_dflash else 8
                b_cands_valid = tuple(w for w in cfg.tiers if w >= min_b and w <= max_w_cap) or (max_w_cap,)
                if sched_type == "static":
                    b_draft = min(cfg.static_width, max_w_cap)
                elif not cfg.adaptive_draft_budget:
                    b_draft = max_w_cap
                elif sched_type in ("vanilla_prism_sync", "vanilla_prism_onchip", "fine_prism"):
                    vp_obj = vprism_sync if sched_type == "vanilla_prism_sync" else (fine_prism if sched_type == "fine_prism" else vprism_onchip)
                    b_draft = max(
                        b_cands_valid,
                        key=lambda b_t: exp_map_prior[b_t] - vp_obj.lam * flat_tier_costs[b_t],
                    )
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

                # Calibrated per-block confidence expectation post-draft (from real DFlash top-1 probs when available)
                if (
                    is_ext_bd
                    and self.has_coupled_dflash
                    and conf_lut is not None
                    and self.draft_top1_probs is not None
                    and self.valid_anchor is not None
                    and self.valid_anchor[st + pos]
                ):
                    exp_map = self._expected_al_from_probs(self.draft_top1_probs[st + pos], cfg.tiers, conf_lut)
                else:
                    exp_map = exp_map_prior

                # Actual drafted width & intra-block verification truncation decision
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
                elif is_ra_prism:
                    req_masks = []
                    exp_q8s = []
                    extra_colds = []
                    extra_confs = []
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
                        ex_c, ex_d = 0, 0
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
                            rm_k = req_masks[k_idx]
                            hot_k, _ = bank_conflict_256_hw(rm_k & prim_pinned_mask_256)
                            cold_k, max_d_k = self._hw_cold_and_eff_depth(
                                rm_k, prim_pinned_mask_256, prim_dual_mask_256, cfg.spill_budget
                            )
                            c_k_fp = float(base_costs[k_idx]) + hot_k * c_hot + (cold_k + extra_colds[k_idx]) * c_cold + (max_d_k + extra_confs[k_idx]) * c_conf
                            s_fp = float(rew_scale) * exp_map[w_t] - fp64_lam * c_k_fp
                            if s_fp > best_s_fp:
                                best_s_fp = s_fp
                                best_k = k_idx
                        W = cfg.tiers[best_k]
                    else:
                        en_mask = 0
                        for i_t, w_t in enumerate(cfg.tiers):
                            if w_t <= eff_cap:
                                en_mask |= (1 << i_t)
                        best_tier, _, _ = ctrl_hw.step(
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
                        )
                        W = min(eff_cap, cfg.tiers[best_tier])
                else:
                    raise ValueError(f"Unknown scheduler_policy={sched_type}")

                w_act = min(W, rem)
                width_hist[W] = width_hist.get(W, 0) + 1
                wh = wl_width_hist.setdefault(wl, {})
                wh[W] = wh.get(W, 0) + 1

                # Ground-truth token acceptance realization: real DFlash trace if present, else empirical fallback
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
                    accepted = int(min(w_act, max(1, int(self.true_accept_len_16[st + pos]))))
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
                    p_cont = _solve_trunc_geom_p(mean_al, w_act)
                    k_acc = 1
                    while k_acc < w_act and rng.random() < p_cont:
                        k_acc += 1
                    accepted = k_acc

                # Update online causal Beta-Bernoulli survival & coherence regime tracker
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

                # ----- Causal Hardware Latency & Energy Across L Real Layers -----
                r_lat_ns = 0.0
                if is_self_bd:
                    # Native self-speculative drafting runs full L layers with block_coreset=0.9 (3D-NMP + SRAM-CIM)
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
                        # Coupled DFlash-b16 pays draft_body(b_draft) + lmhead(b_draft) to inspect top-1 probs, plus 4L W4A8 probes
                        d_l, d_e = draft_cost_lut[b_draft]
                        pr_l, pr_e = lut["probe_lut"][b_draft]
                        d_l += pr_l
                        d_e += pr_e
                    else:
                        # Pre-lm_head Self/legacy gating pays draft_body(b_draft) + probes + lmhead(W)
                        d_l, d_e = draft_body_lut[b_draft]
                        pr_l, pr_e = lut["probe_lut"][b_draft]
                        dlm_l, dlm_e = lut["lmhead_lut"][W]
                        d_l += pr_l + dlm_l
                        d_e += pr_e + dlm_e
                else:
                    d_l, d_e = draft_cost_lut[b_draft]
                r_lat_ns += d_l
                e_draft_pj += d_e

                dn_l, dn_e = lut["dense_lut"][W]
                lm_l, lm_e = lut["lmhead_lut"][W]
                r_lat_ns += dn_l + lm_l
                r_dense_e = dn_e + lm_e
                e_dense_pj += r_dense_e

                r_hot_e = 0.0
                r_cold_e = 0.0
                r_moe_lat = 0.0
                win_slice = self.top8_ids[st + pos : st + pos + w_act]           # [w_act, L, 8]
                acc_slice = self.top8_ids[st + pos : st + pos + accepted]        # [accepted, L, 8]

                flat_win = (layer_offsets + win_slice).ravel()
                counts = np.bincount(flat_win, minlength=L * self.num_experts).reshape(L, self.num_experts)
                tot_expert_toks += int(counts.sum())

                if is_lru_reload:
                    for l in range(L):
                        cache = lru_caches[l]
                        cim_l_acc = 0.0
                        active_eids = np.flatnonzero(counts[l])
                        for eid_raw in active_eids:
                            eid = int(eid_raw)
                            m_tok = int(counts[l, eid])
                            if eid in cache:
                                cache.move_to_end(eid)
                                tot_hot_hits += m_tok
                                cim_l_acc += float(pin_lat_lut[m_tok]) / cfg.sram_cim_parallel_tiles
                                r_hot_e += float(pin_en_lut[m_tok])
                            else:
                                sum_cold_exp_layers += 1
                                cim_l_acc += float(reload_lat_lut[m_tok])
                                r_hot_e += float(reload_en_lut[m_tok])
                                if len(cache) >= per_layer_k_budget and per_layer_k_budget > 0:
                                    cache.popitem(last=False)
                                if per_layer_k_budget > 0:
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

                # Partial-acceptance / rollback GDN recurrent state commit cost (strictly 0 when eff_n_gdn=0)
                r_rb_e = 0.0
                if eff_n_gdn > 0 and (accepted < w_act or (eff_gdn_mode in ("deltalog_sync", "deltalog_async") and w_act > 1)):
                    ov_ns = float(draft_body_lut[b_draft][0]) if (is_ext_bd and (pos + accepted < ln) and eff_gdn_mode == "deltalog_async") else 0.0
                    ckey = (w_act, accepted, round(ov_ns, 2))
                    if ckey not in gdn_commit_cache:
                        gdn_commit_cache[ckey] = nmp_ev.eval_gdn_partial_commit(
                            eff_n_gdn, w_act, accepted, self.arch, mode=eff_gdn_mode, draft_overlap_ns=ov_ns
                        )
                    rb_l_cur, r_rb_e = gdn_commit_cache[ckey]
                    r_lat_ns += rb_l_cur
                e_gdn_rb_pj += r_rb_e

                # Controller latency, energy, and shadow-price update (4-layer probe matching primary+companion)
                r_ctrl_l = 0.0
                r_ctrl_e = 0.0
                if is_ra_prism:
                    r_ctrl_l = cfg.ctrl_eval_latency_ns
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
                    ex_c_act, ex_d_act = 0, 0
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
                        _, _, new_lq8 = ctrl_hw.step(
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
                    r_lat_ns *= (1.0 + cfg.host_sync_penalty_ratio)
                    r_ctrl_e = 5000.0
                    vprism_sync.observe(accepted=accepted, flat_cost_actual=flat_tier_costs[W])
                elif sched_type == "vanilla_prism_onchip":
                    r_ctrl_l = 4.0
                    r_ctrl_e = 45.0
                    vprism_onchip.observe(accepted=accepted, flat_cost_actual=flat_tier_costs[W])
                elif sched_type == "fine_prism":
                    r_ctrl_l = 4.0
                    r_ctrl_e = 45.0
                    fine_prism.observe(accepted=accepted, flat_cost_actual=flat_tier_costs[W])
                elif sched_type == "evict":
                    evict.observe(accepted=accepted, proposed=w_act)
                elif sched_type == "dspark":
                    dspark.observe(accepted=accepted)

                r_lat_ns += r_ctrl_l
                e_ctrl_pj += r_ctrl_e

                tot_lat_ns += r_lat_ns
                seq_lat_ns += r_lat_ns
                seq_en_pj += (d_e + r_dense_e + r_hot_e + r_cold_e + r_rb_e + r_ctrl_e)
                tot_tok += accepted
                tot_rounds += 1
                tot_proposed += w_act
                seq_tok += accepted
                pos += accepted

            if seq_tok > 0 and seq_lat_ns > 0:
                tps_i = seq_tok / (seq_lat_ns * 1e-9)
                e_tok_i = (seq_en_pj * 1e-9) / seq_tok  # mJ / tok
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

        eff_hot_mb = float(cfg.effective_hot_slots(self.arch)) * self.arch.expert_w4_mb if cfg.pinning_policy != "none" else 0.0
        eff_draft_mb = self.arch.draft_sram_mb(cfg.draft_paradigm)
        eff_state_mb = self.arch.gdn_state_mb_fp8_pair if (cfg.use_dual_mode_gdn_sram and (eff_n_gdn > 0 or self.arch.num_attn_layers > 0)) else 0.0
        eff_probe_mb = 1.0 if (cfg.use_4layer_probe and is_ext_bd and cfg.probe_quant_mode != "oracle") else 0.0
        area_info = logic_die_area_breakdown_mm2(
            hot_sram_mb=eff_hot_mb,
            draft_sram_mb=eff_draft_mb,
            state_sram_mb=eff_state_mb,
            probe_sram_mb=eff_probe_mb,
        )
        total_area_mm2 = float(area_info["total_area_mm2"])
        tps_per_mm2 = tps / total_area_mm2 if total_area_mm2 > 0 else 0.0

        return SimulationResult(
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
        )


def bootstrap_micro_and_macro_ci(
    res_num: SimulationResult,
    res_den: SimulationResult,
    metric: str = "speedup",
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Compute paired cluster bootstrap 95% CIs on BOTH micro aggregate and macro mean ratios.

    Guarantees that `micro['point']` equals the corpus-level metric reported in summary tables
    (e.g., total_tokens / total_latency ratio) and lies strictly within its paired cluster CI.
    """
    tok_n = np.asarray(res_num.per_seq_tokens, dtype=np.float64)
    tok_d = np.asarray(res_den.per_seq_tokens, dtype=np.float64)
    lat_n = np.asarray(res_num.per_seq_lat_ms, dtype=np.float64)
    lat_d = np.asarray(res_den.per_seq_lat_ms, dtype=np.float64)
    en_n = np.asarray(res_num.per_seq_energy_total_mj, dtype=np.float64)
    en_d = np.asarray(res_den.per_seq_energy_total_mj, dtype=np.float64)

    n = min(len(tok_n), len(tok_d), len(lat_n), len(lat_d), len(en_n), len(en_d))
    tok_n, tok_d = tok_n[:n], tok_d[:n]
    lat_n, lat_d = lat_n[:n], lat_d[:n]
    en_n, en_d = en_n[:n], en_d[:n]

    seq_tps_n = tok_n / np.maximum(1e-12, lat_n * 1e-3)
    seq_tps_d = tok_d / np.maximum(1e-12, lat_d * 1e-3)
    seq_et_n = en_n / np.maximum(1.0, tok_n)
    seq_et_d = en_d / np.maximum(1.0, tok_d)
    seq_edp_n = (en_n * (lat_n * 1e-3)) / np.maximum(1.0, tok_n ** 2)
    seq_edp_d = (en_d * (lat_d * 1e-3)) / np.maximum(1.0, tok_d ** 2)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    sum_tok_n = tok_n[idx].sum(axis=1)
    sum_tok_d = tok_d[idx].sum(axis=1)
    sum_lat_n = lat_n[idx].sum(axis=1) * 1e-3
    sum_lat_d = lat_d[idx].sum(axis=1) * 1e-3
    sum_en_n = en_n[idx].sum(axis=1)
    sum_en_d = en_d[idx].sum(axis=1)

    if metric == "speedup":
        micro_point = float(res_num.throughput_tok_s / max(1e-12, res_den.throughput_tok_s))
        micro_samples = (sum_tok_n / sum_lat_n) / (sum_tok_d / sum_lat_d)
        macro_point = float(np.mean(seq_tps_n) / np.mean(seq_tps_d))
        macro_samples = seq_tps_n[idx].mean(axis=1) / seq_tps_d[idx].mean(axis=1)
    elif metric == "energy_red_pct":
        micro_point = float((1.0 - res_num.energy_per_tok_mj / max(1e-12, res_den.energy_per_tok_mj)) * 100.0)
        e_n_b = sum_en_n / sum_tok_n
        e_d_b = sum_en_d / sum_tok_d
        micro_samples = (1.0 - e_n_b / e_d_b) * 100.0
        macro_point = float((1.0 - np.mean(seq_et_n) / np.mean(seq_et_d)) * 100.0)
        macro_samples = (1.0 - seq_et_n[idx].mean(axis=1) / seq_et_d[idx].mean(axis=1)) * 100.0
    elif metric == "edp_ratio":
        micro_point = float(res_den.edp_mj_s_per_tok2 / max(1e-15, res_num.edp_mj_s_per_tok2))
        edp_n_b = (sum_en_n * sum_lat_n) / (sum_tok_n ** 2)
        edp_d_b = (sum_en_d * sum_lat_d) / (sum_tok_d ** 2)
        micro_samples = edp_d_b / edp_n_b
        macro_point = float(np.mean(seq_edp_d) / np.mean(seq_edp_n))
        macro_samples = seq_edp_d[idx].mean(axis=1) / seq_edp_n[idx].mean(axis=1)
    else:
        raise ValueError(f"Unknown bootstrap metric={metric}")

    m_lo, m_hi = np.percentile(micro_samples, [2.5, 97.5])
    a_lo, a_hi = np.percentile(macro_samples, [2.5, 97.5])
    return {
        "micro": {"point": round(micro_point, 4), "ci95": [round(float(m_lo), 4), round(float(m_hi), 4)]},
        "macro": {"point": round(macro_point, 4), "ci95": [round(float(a_lo), 4), round(float(a_hi), 4)]},
    }

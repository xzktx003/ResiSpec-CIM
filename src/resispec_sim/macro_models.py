"""CIM-Tuner (evacim) wrapper and SRAM-CIM analytical/trace timing & energy models.

Grounds all SRAM-CIM linear projections in external/CIM-Tuner/evacim/sim.py +
CIMMA_Compiler/compiler_count, with exact separation of:
  - Weight-Stationary Pinned Execution (no per-step Lwt/Lwtp weight reload)
  - Dynamic Weight-Reload Execution (Lwt/Lwtp + L2/DRAM fetch overhead)
  - Dual-Mode On-Chip GDN Recurrent-State Checkpoint SRAM vs off-die DRAM rollback.
"""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CIM_TUNER_DIR = PROJECT_ROOT / "external/CIM-Tuner"
if str(CIM_TUNER_DIR) not in sys.path:
    sys.path.insert(0, str(CIM_TUNER_DIR))

from evacim.cim_acc_config import CIM, CIMACC  # noqa: E402
from evacim.sim import evaluate as evacim_evaluate  # noqa: E402


@contextmanager
def _pushd(path: Path):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


@dataclass(frozen=True)
class ModelArchSpec:
    """Architectural dimensions supporting Hybrid GDN-MoE, Pure-Attn Fine-MoE, and Coarse-MoE."""

    name: str = "Qwen/Qwen3.6-35B-A3B"
    num_layers: int = 40
    num_gdn_layers: int = 30
    num_attn_layers: int = 10
    hidden_size: int = 2048
    num_experts: int = 256
    top_k: int = 8
    moe_intermediate_size: int = 512
    shared_intermediate_size: int = 512
    # Attention dims
    attn_q_heads: int = 16
    attn_kv_heads: int = 2
    attn_head_dim: int = 256
    # GDN dims
    gdn_k_heads: int = 16
    gdn_v_heads: int = 32
    gdn_head_dim: int = 128
    # Draft model specs
    draft_dflash_layers: int = 5
    draft_dflash_taps: int = 5
    draft_dflash_inter: int = 6144
    draft_dflash_q_dim: int = 2048
    draft_dflash_kv_dim: int = 256
    draft_mtp_layers: int = 1
    draft_mtp_inter: int = 4096
    vocab_size: int = 248320

    @property
    def expert_w4_mb(self) -> float:
        """MiB per routed W4 expert (gate + up + down: 3 * hidden * inter * 4 bits)."""
        bits = 3 * self.hidden_size * self.moe_intermediate_size * 4
        return bits / (8.0 * 1024.0 * 1024.0)

    @property
    def gdn_state_mb_fp8_pair(self) -> float:
        """MB reserved on-die for dual-mode active/shadow GDN state SRAM or reconfigurable KV buffer."""
        return 24.0 if self.num_gdn_layers > 0 or self.num_attn_layers > 0 else 0.0

    @property
    def onchip_kv_tokens_capacity(self) -> int:
        """Tokens of FP8 KV cache storable inside the 24 MiB SRAM when reconfigured for Pure-Attn MoE."""
        if self.num_gdn_layers > 0 or self.num_attn_layers <= 0:
            return 0
        bytes_per_tok = self.num_attn_layers * 2 * self.attn_kv_heads * self.attn_head_dim * 1
        return int((24 * 1024 * 1024) // max(1, bytes_per_tok))

    @property
    def probe_4l_w4_mb(self) -> float:
        """MiB for 4-layer W4-quantized gate/distilled routing lookahead matrices."""
        return float(4 * self.hidden_size * self.num_experts * 4) / (8.0 * 1024.0 * 1024.0)

    @property
    def dflash2_w4_mb(self) -> float:
        """W4 body weight MiB for pinned SRAM-CIM block-diffusion draft model."""
        per_layer_params = (
            self.hidden_size * self.draft_dflash_q_dim
            + 2 * self.hidden_size * self.draft_dflash_kv_dim
            + self.draft_dflash_q_dim * self.hidden_size
            + 3 * self.hidden_size * self.draft_dflash_inter
        )
        fc_params = self.draft_dflash_taps * self.hidden_size * self.hidden_size
        total_params = self.draft_dflash_layers * per_layer_params + fc_params
        return total_params * 0.5 / (1024.0 * 1024.0)

    @property
    def mtp_w4_mb(self) -> float:
        """MTP-1 single-layer W4 draft weights (shares target lm_head)."""
        params = (
            self.hidden_size * 4096
            + 2 * self.hidden_size * 512
            + 4096 * self.hidden_size
            + 3 * self.hidden_size * self.draft_mtp_inter
            + self.hidden_size * 2048 * 2
        )
        return params * 0.5 / (1024.0 * 1024.0)

    def exact_draft_mxfp4_mib(self, paradigm: str) -> float:
        """Exact 64B-aligned MXFP4+E8M0 g32 draft body footprint (MiB) from real .safetensors headers."""
        if paradigm in ("none", "clover_self_coreset"):
            return 0.0
        if paradigm == "dflash_6l":
            return 195.5576
        if paradigm == "dflash2":
            if self.draft_dflash_layers >= 6 or self.draft_dflash_q_dim >= 4096:
                return 195.5576
            return 135.7890
        if paradigm in ("mtp3", "mtp7"):
            return 27.1055
        if paradigm in ("mtp3_w8", "mtp7_w8"):
            return 54.2110
        return 0.0

    def draft_sram_mb(self, paradigm: str) -> float:
        """Grounded MXFP4+E8M0 g32 draft body footprint (MiB) required if 100% pinned in CIM."""
        return self.exact_draft_mxfp4_mib(paradigm)

    def deltalog_sram_breakdown(
        self,
        block_w: int = 16,
        state_dtype: str = "fp8",
    ) -> Dict[str, float]:
        """Partition the fixed 24 MiB on-die State/KV SRAM across GDN committed state, Rank-1 Delta-Log, and Hybrid Attn KV."""
        if self.num_gdn_layers <= 0:
            return {
                "total_sram_mib": 24.0,
                "committed_state_mib": 0.0,
                "deltalog_mib": 0.0,
                "hybrid_kv_mib": 24.0,
                "hybrid_kv_tokens": float(self.onchip_kv_tokens_capacity),
            }
        # MXFP6 = 6-bit element payload (0.75 B) + 1 byte E8M0 shared exponent per 32 elems (1/32 B) = 0.78125 B/elem
        elem_bytes = (0.75 + 1.0 / 32.0) if state_dtype == "mxfp6" else 1.0
        committed_bytes = float(self.num_gdn_layers * self.gdn_v_heads * (self.gdn_head_dim ** 2)) * elem_bytes
        log_depth = max(16, int(block_w))
        # Per accepted/proposed step per layer: FP8 keys + FP8 delta_v + FP16 (alpha, beta) per v_head
        step_delta_bytes = float(
            self.num_gdn_layers
            * (
                (self.gdn_k_heads * self.gdn_head_dim + self.gdn_v_heads * self.gdn_head_dim) * 1
                + self.gdn_v_heads * 4
            )
        )
        deltalog_bytes = float(log_depth) * step_delta_bytes
        total_bytes = 24.0 * 1024.0 * 1024.0
        free_kv_bytes = max(0.0, total_bytes - committed_bytes - deltalog_bytes)
        attn_tok_bytes = max(1, self.num_attn_layers * 2 * self.attn_kv_heads * self.attn_head_dim)
        hybrid_kv_tokens = int(free_kv_bytes // float(attn_tok_bytes))
        mib = 1024.0 * 1024.0
        return {
            "total_sram_mib": 24.0,
            "committed_state_mib": round(committed_bytes / mib, 4),
            "deltalog_mib": round(deltalog_bytes / mib, 4),
            "hybrid_kv_mib": round(free_kv_bytes / mib, 4),
            "hybrid_kv_tokens": float(hybrid_kv_tokens),
        }


def logic_die_area_breakdown_mm2(
    hot_sram_mb: float,
    draft_sram_mb: float = 18.0,
    state_sram_mb: float = 24.0,
    probe_sram_mb: float = 1.0,
    cim_mm2_per_mb: float | None = None,
    sram6t_mm2_per_mb: float | None = None,
    base_logic_mm2: float | None = None,
    density_profile: str = "EvaCIM_SCR32_28nm",
    has_gdn: bool = True,
    gdn_logic_mm2: float | None = None,
    ctrl_rtl_mm2: float | None = None,
    global_overhead_frac: float | None = None,
) -> Dict[str, float]:
    """28nm/7nm Logic-die silicon area breakdown grounded in calibrated CIM-Tuner SCR=32/64/ISSCC26 density."""
    # Density presets synchronized with physical_draft_hierarchy.DENSITY_PROFILES
    presets = {
        "EvaCIM_SCR32_28nm": (3.9349, 2.6899, 20.23, 4.5536, 0.1294, 0.15),
        "EvaCIM_SCR64_28nm": (3.3124, 1.5200, 20.23, 4.5536, 0.1294, 0.15),
        "ISSCC26_RawTile_28nm": (21.8453, 1.5200, 20.23, 4.5536, 0.1294, 0.15),
        "CoPackaged_7nm_Tier0": (1.4200, 0.4200, 9.50, 0.4500, 0.0220, 0.15),
        "Legacy_Optimistic_28nm": (0.9200, 0.5000, 20.23, 4.5536, 0.0857, 0.00),
    }
    p_cim, p_s6, p_base, p_gdn, p_ctrl, p_ov = presets.get(density_profile, presets["EvaCIM_SCR32_28nm"])
    cim_d = p_cim if cim_mm2_per_mb is None else float(cim_mm2_per_mb)
    s6_d = p_s6 if sram6t_mm2_per_mb is None else float(sram6t_mm2_per_mb)
    base_d = p_base if base_logic_mm2 is None else float(base_logic_mm2)
    gdn_d = (p_gdn if gdn_logic_mm2 is None else float(gdn_logic_mm2)) if has_gdn else 0.0
    ctrl_d = p_ctrl if ctrl_rtl_mm2 is None else float(ctrl_rtl_mm2)
    ov_f = p_ov if global_overhead_frac is None else float(global_overhead_frac)
    if cim_mm2_per_mb is not None and global_overhead_frac is None and abs(cim_mm2_per_mb - 0.92) < 1e-6:
        ov_f = 0.0

    hot_area = float(max(0.0, hot_sram_mb)) * cim_d
    draft_area = float(max(0.0, draft_sram_mb)) * cim_d
    state_area = float(max(0.0, state_sram_mb)) * s6_d
    probe_area = float(max(0.0, probe_sram_mb)) * cim_d
    sub_total = hot_area + draft_area + state_area + probe_area + base_d + gdn_d + ctrl_d
    global_ov = sub_total * ov_f
    total_area = sub_total + global_ov
    return {
        "hot_cim_mm2": round(hot_area, 3),
        "draft_cim_mm2": round(draft_area, 3),
        "state_sram_mm2": round(state_area, 3),
        "probe_cim_mm2": round(probe_area, 3),
        "base_logic_mm2": round(base_d, 3),
        "gdn_engine_mm2": round(gdn_d, 4),
        "ctrl_rtl_mm2": round(ctrl_d, 4),
        "global_overhead_mm2": round(global_ov, 3),
        "total_area_mm2": round(total_area, 3),
    }


QWEN36_35B_SPEC = ModelArchSpec(
    name="Qwen/Qwen3.6-35B-A3B",
    num_layers=40,
    num_gdn_layers=30,
    num_attn_layers=10,
    hidden_size=2048,
    num_experts=256,
    top_k=8,
    moe_intermediate_size=512,
    shared_intermediate_size=512,
    attn_q_heads=16,
    attn_kv_heads=2,
    attn_head_dim=256,
    draft_dflash_layers=6,
    draft_dflash_taps=8,
    draft_dflash_inter=6144,
    draft_dflash_q_dim=4096,
    draft_dflash_kv_dim=1024,
    vocab_size=248320,
)

QWEN4_35B_SPEC = ModelArchSpec(
    name="Qwen/Qwen4-35B-A3B",
    num_layers=40,
    num_gdn_layers=30,
    num_attn_layers=10,
    hidden_size=2048,
    num_experts=256,
    top_k=8,
    moe_intermediate_size=512,
    shared_intermediate_size=512,
    attn_q_heads=16,
    attn_kv_heads=2,
    attn_head_dim=256,
    draft_dflash_layers=5,
    draft_dflash_taps=5,
    draft_dflash_inter=6144,
    draft_dflash_q_dim=2048,
    draft_dflash_kv_dim=256,
    vocab_size=248320,
)

CLOVER_35B_SPEC = ModelArchSpec(
    name="Diffuspace/Clover-35B-A3B-Preview",
    num_layers=40,
    num_gdn_layers=30,
    num_attn_layers=10,
    hidden_size=2048,
    num_experts=256,
    top_k=8,
    moe_intermediate_size=512,
    shared_intermediate_size=512,
    attn_q_heads=16,
    attn_kv_heads=2,
    attn_head_dim=256,
    draft_dflash_layers=0,
    draft_dflash_taps=0,
    vocab_size=248320,
)

QWEN3_30B_A3B_SPEC = ModelArchSpec(
    name="Qwen/Qwen3-30B-A3B",
    num_layers=48,
    num_gdn_layers=0,
    num_attn_layers=48,
    hidden_size=2048,
    num_experts=128,
    top_k=8,
    moe_intermediate_size=768,
    shared_intermediate_size=0,
    attn_q_heads=32,
    attn_kv_heads=4,
    attn_head_dim=128,
    draft_dflash_layers=5,
    draft_dflash_taps=5,
    draft_dflash_inter=6144,
    draft_dflash_q_dim=2048,
    draft_dflash_kv_dim=256,
    vocab_size=151936,
)

FINE_64E_SPEC = ModelArchSpec(
    name="FineMoE-64E-48L",
    num_layers=48,
    num_gdn_layers=0,
    num_attn_layers=48,
    hidden_size=2048,
    num_experts=64,
    top_k=8,
    moe_intermediate_size=768,
    shared_intermediate_size=0,
    attn_q_heads=32,
    attn_kv_heads=4,
    attn_head_dim=128,
    draft_dflash_layers=5,
    draft_dflash_taps=5,
    draft_dflash_inter=6144,
    draft_dflash_q_dim=2048,
    draft_dflash_kv_dim=256,
    vocab_size=151936,
)

MIXTRAL_8X7B_SPEC = ModelArchSpec(
    name="mistralai/Mixtral-8x7B",
    num_layers=32,
    num_gdn_layers=0,
    num_attn_layers=32,
    hidden_size=4096,
    num_experts=8,
    top_k=2,
    moe_intermediate_size=14336,
    shared_intermediate_size=0,
    attn_q_heads=32,
    attn_kv_heads=8,
    attn_head_dim=128,
    draft_dflash_layers=5,
    draft_dflash_taps=5,
    draft_dflash_inter=6144,
    draft_dflash_q_dim=2048,
    draft_dflash_kv_dim=256,
    vocab_size=32000,
)


DEFAULT_MODEL_SPEC = QWEN4_35B_SPEC


@dataclass(frozen=True)
class CIMMacroEvalResult:
    """Decomposed metrics for one linear operator (N, K, M) on an SRAM-CIM cluster."""

    cfg_name: str
    N: int
    K: int
    M: int
    freq_mhz: float
    pinned_cycles: float
    pinned_latency_ns: float
    pinned_l1_energy_pj: float
    pinned_l2_energy_pj: float
    reload_extra_cycles: float
    reload_sram_write_energy_pj: float
    reload_offchip_energy_pj: float
    total_ops: float
    cluster_area_um2: float
    # L1 breakdown from CIM-Tuner energy matrix columns (after removing Lwt/Lwtp):
    # 0:fd_is, 1:fd_reg, 2:cims, 3:macros_reg, 4:gd_os, 5:gd_reg, 6:top_reg
    l1_component_pj: Tuple[float, ...]

    @property
    def pinned_total_energy_pj(self) -> float:
        return self.pinned_l1_energy_pj + self.pinned_l2_energy_pj

    @property
    def reload_total_latency_ns(self) -> float:
        return (self.pinned_cycles + self.reload_extra_cycles) * (1000.0 / self.freq_mhz)

    @property
    def reload_total_energy_pj(self) -> float:
        return (
            self.pinned_total_energy_pj
            + self.reload_sram_write_energy_pj
            + self.reload_offchip_energy_pj
        )


MACRO_CFG_PATHS = {
    "FPCIM@ISSCC23": "FPCIM@ISSCC23.cfg",
    "TP-DCIM@ICCAD24": "TP-DCIM@ICCAD24.cfg",
    "MXFP-CIM@ISSCC26": "MXFP-CIM@ISSCC26.cfg",
}


class CIMSramEvaluator:
    """Memoized evaluator around external/CIM-Tuner/evacim."""

    def __init__(
        self,
        macro_key: str = "MXFP-CIM@ISSCC26",
        bus_width_gbps: float = 128.0,
        macro_row: int = 8,
        macro_col: int = 8,
        scr: int | None = None,
        is_size_kb: int = 256,
        os_size_kb: int = 256,
        offchip_reload_bw_gbps: float = 256.0,
        offchip_reload_pj_per_bit: float = 4.08,  # 0.88 pJ/b 3D-HB link + 3.2 pJ/b DRAM bank read
    ) -> None:
        if macro_key not in MACRO_CFG_PATHS:
            raise ValueError(f"Unknown macro_key={macro_key}, choose from {list(MACRO_CFG_PATHS)}")
        self.macro_key = macro_key
        self.cfg_rel = f"./cim_config/{MACRO_CFG_PATHS[macro_key]}"
        self.bus_width_gbps = bus_width_gbps
        self.macro_row = macro_row
        self.macro_col = macro_col
        self.is_size_kb = is_size_kb
        self.os_size_kb = os_size_kb
        self.offchip_reload_bw_gbps = offchip_reload_bw_gbps
        self.offchip_reload_pj_per_bit = offchip_reload_pj_per_bit

        with _pushd(CIM_TUNER_DIR):
            self.cim = CIM(self.cfg_rel)
            eff_scr = scr if scr is not None else max(self.cim.initial_scr, 4)
            self.scr = eff_scr
            self.acc = CIMACC(
                self.cim,
                bus_width=bus_width_gbps,
                macro_row=macro_row,
                macro_col=macro_col,
                scr=eff_scr,
                is_size=is_size_kb,
                os_size=os_size_kb,
            )
        self._cache: Dict[Tuple[int, int, int, str], CIMMacroEvalResult] = {}

    @property
    def weight_bits(self) -> int:
        return int(self.cim.data_width_weight)

    @property
    def macro_peak_ee_tops_w(self) -> float:
        return float(self.cim.ee)

    def eval_proj(self, M: int, K: int, N: int, dataflow: str = "NR_WP_AF") -> CIMMacroEvalResult:
        """Evaluate linear GEMM Y[M, N] = X[M, K] @ W[K, N]^T.

        Note from compiler_count.c: NR_WP_AF expects ('proj', (N, K, M)).
        """
        key = (M, K, N, dataflow)
        if key in self._cache:
            return self._cache[key]

        with _pushd(CIM_TUNER_DIR):
            res = evacim_evaluate(self.acc, ("proj", (N, K, M)), dataflow)

        ic = res["icnt"]
        en = res["energy"]
        norm_a = self.acc.cim.data_width_input * self.acc.AL / self.acc.CIMsComputeWidth
        norm_b = self.acc.cim.data_width_weight * self.acc.AL / self.acc.CIMsWriteWidth

        # Strip Lwt/Lwtp (indices 2, 3) for strictly pinned weight-stationary execution
        pinned_cyc = float(ic[0] + ic[1] + sum(ic[4:15]) * norm_a + ic[15] + ic[16])
        pinned_lat_ns = pinned_cyc * (1000.0 / float(self.acc.freq))

        pin_vec = np.maximum(0.0, en[18, :7] - en[2, :7] - en[3, :7])
        pinned_l1_pj = float(np.sum(pin_vec))

        # L2 activation read+write traffic (strip icnt[2:4] weight-load bits)
        l2_bits_pinned = float(
            max(0.0, (ic[0] + ic[1] + sum(ic[9:16]) - ic[19] - ic[20]) + (sum(ic[7:9]) + sum(ic[12:14]) - ic[20]))
            * self.acc.BUS_WIDTH_real
        )
        pinned_l2_pj = l2_bits_pinned * self.acc.bit_energy_L2

        # Dynamic weight-reload penalty: SRAM write cycles + DRAM->SRAM fetch latency & energy
        sram_write_cyc = float(sum(ic[2:4]) * norm_b)
        weight_bits_actual = float(K * N * self.weight_bits)
        dram_fetch_ns = weight_bits_actual / (8.0 * self.offchip_reload_bw_gbps)  # bits / (8*GB/s) = ns
        dram_fetch_cyc = dram_fetch_ns * (float(self.acc.freq) / 1000.0)
        # Write-into-CIM SRAM + off-die DRAM fetch overlapped up to SRAM write port
        reload_extra_cyc = max(sram_write_cyc, dram_fetch_cyc)
        reload_sram_write_pj = float(en[2, 7] + en[3, 7])
        reload_offchip_pj = weight_bits_actual * self.offchip_reload_pj_per_bit

        out = CIMMacroEvalResult(
            cfg_name=self.macro_key,
            N=N,
            K=K,
            M=M,
            freq_mhz=float(self.acc.freq),
            pinned_cycles=pinned_cyc,
            pinned_latency_ns=pinned_lat_ns,
            pinned_l1_energy_pj=pinned_l1_pj,
            pinned_l2_energy_pj=pinned_l2_pj,
            reload_extra_cycles=reload_extra_cyc,
            reload_sram_write_energy_pj=reload_sram_write_pj,
            reload_offchip_energy_pj=reload_offchip_pj,
            total_ops=float(2.0 * M * K * N),
            cluster_area_um2=float(res["area"][7]),
            l1_component_pj=tuple(float(x) for x in pin_vec),
        )
        self._cache[key] = out
        return out

    def eval_expert_pinned(self, M_tok: int, spec: ModelArchSpec = DEFAULT_MODEL_SPEC) -> Tuple[float, float, Tuple[float, ...]]:
        """Evaluate one pinned W4 expert FFN (gate + up + down) on SRAM-CIM."""
        if M_tok <= 0:
            return 0.0, 0.0, (0.0,) * 7
        g = self.eval_proj(M_tok, spec.hidden_size, spec.moe_intermediate_size)
        u = self.eval_proj(M_tok, spec.hidden_size, spec.moe_intermediate_size)
        d = self.eval_proj(M_tok, spec.moe_intermediate_size, spec.hidden_size)
        lat_ns = g.pinned_latency_ns + u.pinned_latency_ns + d.pinned_latency_ns
        en_pj = g.pinned_total_energy_pj + u.pinned_total_energy_pj + d.pinned_total_energy_pj
        vec = tuple(g.l1_component_pj[i] + u.l1_component_pj[i] + d.l1_component_pj[i] for i in range(7))
        return lat_ns, en_pj, vec

    def eval_expert_reload(self, M_tok: int, spec: ModelArchSpec = DEFAULT_MODEL_SPEC) -> Tuple[float, float]:
        """Evaluate one unpinned cold W4 expert dynamically reloaded into SRAM-CIM (AccelCIM-Reload)."""
        if M_tok <= 0:
            return 0.0, 0.0
        g = self.eval_proj(M_tok, spec.hidden_size, spec.moe_intermediate_size)
        u = self.eval_proj(M_tok, spec.hidden_size, spec.moe_intermediate_size)
        d = self.eval_proj(M_tok, spec.moe_intermediate_size, spec.hidden_size)
        lat_ns = g.reload_total_latency_ns + u.reload_total_latency_ns + d.reload_total_latency_ns
        en_pj = g.reload_total_energy_pj + u.reload_total_energy_pj + d.reload_total_energy_pj
        return lat_ns, en_pj

    def eval_draft_forward(
        self,
        paradigm: str,
        width: int,
        spec: ModelArchSpec = DEFAULT_MODEL_SPEC,
    ) -> Tuple[float, float]:
        """Evaluate draft step latency (ns) and energy (pJ) on SRAM-CIM pinned draft array.

        - 'dflash2' / 'dflash_6l': 1 parallel block-diffusion step over B tokens across draft layers.
        - 'mtp3' / 'mtp7': K sequential M=1 autoregressive steps across W4 MTP-1 layer.
        - 'mtp3_w8' / 'mtp7_w8': K sequential M=1 steps across W8-Linear lossless MTP-1 layer.
        """
        if paradigm in ("dflash2", "dflash_6l"):
            B = max(1, int(width))
            n_layers = 6 if paradigm == "dflash_6l" and spec.draft_dflash_layers < 6 else max(1, spec.draft_dflash_layers)
            q_d = spec.draft_dflash_q_dim
            kv_d = spec.draft_dflash_kv_dim
            taps = max(1, spec.draft_dflash_taps)
            q = self.eval_proj(B, spec.hidden_size, q_d)
            k = self.eval_proj(B, spec.hidden_size, kv_d)
            v = self.eval_proj(B, spec.hidden_size, kv_d)
            o = self.eval_proj(B, q_d, spec.hidden_size)
            gu = self.eval_proj(B, spec.hidden_size, spec.draft_dflash_inter)
            dn = self.eval_proj(B, spec.draft_dflash_inter, spec.hidden_size)
            one_layer_lat = q.pinned_latency_ns + k.pinned_latency_ns + v.pinned_latency_ns + o.pinned_latency_ns + 2 * gu.pinned_latency_ns + dn.pinned_latency_ns
            one_layer_en = q.pinned_total_energy_pj + k.pinned_total_energy_pj + v.pinned_total_energy_pj + o.pinned_total_energy_pj + 2 * gu.pinned_total_energy_pj + dn.pinned_total_energy_pj
            fc = self.eval_proj(B, taps * spec.hidden_size, spec.hidden_size)
            total_lat = n_layers * one_layer_lat + fc.pinned_latency_ns
            total_en = n_layers * one_layer_en + fc.pinned_total_energy_pj
            return total_lat, total_en
        elif paradigm in ("mtp3", "mtp7", "mtp3_w8", "mtp7_w8"):
            K = 3 if "3" in paradigm else 7
            if width > 0:
                K = int(width)
            q = self.eval_proj(1, spec.hidden_size, 4096)
            k = self.eval_proj(1, spec.hidden_size, 512)
            v = self.eval_proj(1, spec.hidden_size, 512)
            o = self.eval_proj(1, 4096, spec.hidden_size)
            gu = self.eval_proj(1, spec.hidden_size, spec.draft_mtp_inter)
            dn = self.eval_proj(1, spec.draft_mtp_inter, spec.hidden_size)
            is_w8 = "w8" in paradigm
            # Bit-serial CIM array running W8 linear weights executes 2x 4-bit macro passes while sharing L2 IO
            l1_mult = 2.0 if is_w8 else 1.0
            lat_mult = 1.85 if is_w8 else 1.0
            step_lat = lat_mult * (q.pinned_latency_ns + k.pinned_latency_ns + v.pinned_latency_ns + o.pinned_latency_ns + 2 * gu.pinned_latency_ns + dn.pinned_latency_ns)
            step_l1 = l1_mult * (q.pinned_l1_energy_pj + k.pinned_l1_energy_pj + v.pinned_l1_energy_pj + o.pinned_l1_energy_pj + 2 * gu.pinned_l1_energy_pj + dn.pinned_l1_energy_pj)
            step_l2 = q.pinned_l2_energy_pj + k.pinned_l2_energy_pj + v.pinned_l2_energy_pj + o.pinned_l2_energy_pj + 2 * gu.pinned_l2_energy_pj + dn.pinned_l2_energy_pj
            return K * step_lat, K * (step_l1 + step_l2)
        else:
            raise ValueError(f"Unsupported draft paradigm: {paradigm}")

    def eval_probe_lookahead(
        self,
        width: int,
        num_probe_layers: int = 4,
        draft_hidden: int | None = None,
        spec: ModelArchSpec = DEFAULT_MODEL_SPEC,
    ) -> Tuple[float, float]:
        """Evaluate pinned W4A8 linear routing-lookahead probes evaluated before target layer execution."""
        if num_probe_layers <= 0 or spec.num_experts <= 0:
            return 0.0, 0.0
        m_tok = max(1, int(width))
        h_in = int(draft_hidden) if draft_hidden is not None else spec.hidden_size
        res = self.eval_proj(m_tok, h_in, spec.num_experts)
        return float(num_probe_layers) * res.pinned_latency_ns, float(num_probe_layers) * res.pinned_total_energy_pj

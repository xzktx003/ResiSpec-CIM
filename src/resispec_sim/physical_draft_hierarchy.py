"""Physical silicon density, real DFlash/MTP weight ledger, weight-pool conservation,
streaming/double-buffer/NMP-draft execution, and 3-clock-domain accounting for ResiSpec-CIM v5.0.

All simulated silicon areas, latencies, energy, and power metrics under analytical/trace hardware
models represent non-silicon model estimates grounded in CIM-Tuner (evacim), ISSCC'26 MXFP-CIM,
H2-LLM (ISCA'25) 3D-HB NMP specs, Yosys 0.71 + OpenSTA signoff, and real .safetensors headers.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .h2_nmp_models import H2NMPEvaluator
from .macro_models import CIMSramEvaluator, ModelArchSpec, QWEN36_35B_SPEC

MIB = float(1024 * 1024)

QWEN36_DFLASH_SAFETENSORS = Path("./local_env")
QWEN4_DFLASH2_SAFETENSORS = Path("./local_env")


@dataclass(frozen=True)
class DensityProfile:
    """Calibrated CMOS/CIM/6T-SRAM density, 3-clock-domain, and static-power profile."""

    name: str
    process_nm: int
    source_citation: str
    cim_mm2_per_mib: float
    sram6t_mm2_per_mib: float
    probe_mm2_per_mib: float
    base_logic_mm2: float
    gdn_1024lane_mm2: float
    ctrl_rtl_mm2: float
    global_overhead_frac: float
    f_ctrl_mhz: float
    f_cim_mhz: float
    f_nmp_gdn_mhz: float
    cim_static_mw_per_mib: float
    sram_static_mw_per_mib: float
    logic_static_mw: float
    dram_background_mw: float
    is_legacy_reference: bool = False


DENSITY_PROFILES: Dict[str, DensityProfile] = {
    "EvaCIM_SCR32_28nm": DensityProfile(
        name="EvaCIM_SCR32_28nm",
        process_nm=28,
        source_citation=(
            "CIM-Tuner evacim MXFP-CIM@ISSCC26 8x8 cluster @ SCR=32 (3.9349 mm2/MiB) + "
            "28nm 6T SRAM (2.6899 mm2/MiB) + 15% global routing + cross-PDK OpenSTA 28nm projection (4.5536 mm2 GDN-64, 0.1294 mm2 ctrl)"
        ),
        cim_mm2_per_mib=3.9349,
        sram6t_mm2_per_mib=2.6899,
        probe_mm2_per_mib=3.9349,
        base_logic_mm2=20.23,
        gdn_1024lane_mm2=4.5536,
        ctrl_rtl_mm2=0.1294,
        global_overhead_frac=0.15,
        f_ctrl_mhz=250.0,
        f_cim_mhz=400.0,
        f_nmp_gdn_mhz=500.0,
        cim_static_mw_per_mib=0.22,
        sram_static_mw_per_mib=0.35,
        logic_static_mw=15.0,
        dram_background_mw=300.0,
        is_legacy_reference=False,
    ),
    "EvaCIM_SCR64_28nm": DensityProfile(
        name="EvaCIM_SCR64_28nm",
        process_nm=28,
        source_citation=(
            "CIM-Tuner evacim MXFP-CIM@ISSCC26 8x8 cluster @ SCR=64 (3.3124 mm2/MiB) + "
            "28nm HD 6T SRAM (1.52 mm2/MiB) + 15% global routing"
        ),
        cim_mm2_per_mib=3.3124,
        sram6t_mm2_per_mib=1.52,
        probe_mm2_per_mib=3.3124,
        base_logic_mm2=20.23,
        gdn_1024lane_mm2=3.4667,
        ctrl_rtl_mm2=0.1294,
        global_overhead_frac=0.15,
        f_ctrl_mhz=250.0,
        f_cim_mhz=400.0,
        f_nmp_gdn_mhz=500.0,
        cim_static_mw_per_mib=0.15,
        sram_static_mw_per_mib=0.35,
        logic_static_mw=15.0,
        dram_background_mw=300.0,
        is_legacy_reference=False,
    ),
    "ISSCC26_RawTile_28nm": DensityProfile(
        name="ISSCC26_RawTile_28nm",
        process_nm=28,
        source_citation=(
            "Si Xin ISSCC'26 30.1 Demo Handout (54 Kibit / 0.144 mm2 = 21.8453 mm2/MiB) + "
            "28nm HD 6T SRAM (1.52 mm2/MiB) + 15% global routing"
        ),
        cim_mm2_per_mib=21.8453,
        sram6t_mm2_per_mib=1.52,
        probe_mm2_per_mib=21.8453,
        base_logic_mm2=20.23,
        gdn_1024lane_mm2=3.4667,
        ctrl_rtl_mm2=0.1294,
        global_overhead_frac=0.15,
        f_ctrl_mhz=250.0,
        f_cim_mhz=400.0,
        f_nmp_gdn_mhz=500.0,
        cim_static_mw_per_mib=1.4372,
        sram_static_mw_per_mib=0.35,
        logic_static_mw=15.0,
        dram_background_mw=300.0,
        is_legacy_reference=False,
    ),
    "CoPackaged_7nm_Tier0": DensityProfile(
        name="CoPackaged_7nm_Tier0",
        process_nm=7,
        source_citation=(
            "7nm FinFET high-SCR Digital CIM (1.42 mm2/MiB) + 7nm HD 6T SRAM (0.42 mm2/MiB) + "
            "ASAP7 500 MHz signoff + 15% NoC overhead"
        ),
        cim_mm2_per_mib=1.42,
        sram6t_mm2_per_mib=0.42,
        probe_mm2_per_mib=1.42,
        base_logic_mm2=9.50,
        gdn_1024lane_mm2=0.45,
        ctrl_rtl_mm2=0.022,
        global_overhead_frac=0.15,
        f_ctrl_mhz=500.0,
        f_cim_mhz=500.0,
        f_nmp_gdn_mhz=500.0,
        cim_static_mw_per_mib=0.12,
        sram_static_mw_per_mib=0.45,
        logic_static_mw=4.0,
        dram_background_mw=300.0,
        is_legacy_reference=False,
    ),
    "Legacy_Optimistic_28nm": DensityProfile(
        name="Legacy_Optimistic_28nm",
        process_nm=28,
        source_citation="Legacy pre-remediation 0.92 mm2/MiB + 500 MHz + 0 leakage reference (for audit comparison)",
        cim_mm2_per_mib=0.92,
        sram6t_mm2_per_mib=0.50,
        probe_mm2_per_mib=0.92,
        base_logic_mm2=20.23,
        gdn_1024lane_mm2=3.4667,
        ctrl_rtl_mm2=0.0857,
        global_overhead_frac=0.0,
        f_ctrl_mhz=500.0,
        f_cim_mhz=400.0,
        f_nmp_gdn_mhz=500.0,
        cim_static_mw_per_mib=0.0,
        sram_static_mw_per_mib=0.0,
        logic_static_mw=0.0,
        dram_background_mw=0.0,
        is_legacy_reference=True,
    ),
}


@dataclass(frozen=True)
class DraftWeightBreakdown:
    paradigm: str
    footprint_mode: str
    total_mib: float
    fc_mib: float
    layer_mib: float
    num_layers: int
    raw_w4_body_mib: float
    int4_g128_body_mib: float
    mxfp4_body_mib: float
    lm_head_mxfp4_mib: float
    selector_codebook_w4_mib: float
    is_mtp: bool
    is_self_spec: bool


@dataclass(frozen=True)
class DraftPlacementPlan:
    draft_mib_total: float
    draft_pinned_mib: float
    hot_pinned_mib: float
    staging_buffer_mib: float
    unpinned_draft_mib: float
    pinned_fc: bool
    pinned_layer_count: int
    hot_slots_count: int
    allocation_policy: str
    draft_exec_mode: str


@dataclass(frozen=True)
class DraftExecResult:
    width: int
    draft_exec_mode: str
    total_latency_ns: float
    compute_latency_ns: float
    bus_fetch_latency_ns: float
    cim_write_latency_ns: float
    exposed_stall_ns: float
    prefetched_bytes: float
    dram_bytes_transferred: float
    normal_ch_bytes: float
    nmp_ch_bytes: float
    total_energy_pj: float
    compute_energy_pj: float
    dram_io_energy_pj: float
    cim_write_energy_pj: float
    uses_normal_bus: bool
    uses_nmp_channels: bool


def _align64(nbytes: int) -> int:
    return ((nbytes + 63) // 64) * 64


def _quant_bytes(params: int, is_norm: bool, scheme: str) -> int:
    if params <= 0:
        return 0
    if is_norm:
        return _align64(params * 2)  # RMSNorm kept in BF16
    if scheme == "raw_w4":
        return _align64((params + 1) // 2)
    if scheme == "int4_g128":
        return _align64((params + 1) // 2 + ((params + 127) // 128) * 2)
    if scheme == "mxfp4":
        return _align64((params + 1) // 2 + ((params + 31) // 32))
    raise ValueError(f"Unknown quant scheme={scheme}")


def _body_mib_for_scheme(raw_b: int, g128_b: int, mx_b: int, scheme: str) -> float:
    if scheme == "raw_w4_real":
        return round(raw_b / MIB, 4)
    if scheme == "int4_g128_real":
        return round(g128_b / MIB, 4)
    if scheme == "mxfp4_real":
        return round(mx_b / MIB, 4)
    raise ValueError(f"Unknown scheme={scheme}")


def audit_draft_safetensors(
    paradigm: str,
    arch: ModelArchSpec = QWEN36_35B_SPEC,
    footprint_mode: str = "mxfp4_real",
) -> DraftWeightBreakdown:
    """Compute exact 64B-aligned MXFP4/INT4-g128/RawW4 draft body, fc, and per-layer footprints."""
    if paradigm in ("none", "clover_self_coreset"):
        return DraftWeightBreakdown(
            paradigm=paradigm,
            footprint_mode=footprint_mode,
            total_mib=0.0,
            fc_mib=0.0,
            layer_mib=0.0,
            num_layers=0,
            raw_w4_body_mib=0.0,
            int4_g128_body_mib=0.0,
            mxfp4_body_mib=0.0,
            lm_head_mxfp4_mib=round(_quant_bytes(arch.vocab_size * arch.hidden_size, False, "mxfp4") / MIB, 4),
            selector_codebook_w4_mib=0.0,
            is_mtp=False,
            is_self_spec=(paradigm == "clover_self_coreset"),
        )

    lm_mib = round(_quant_bytes(arch.vocab_size * arch.hidden_size, False, "mxfp4") / MIB, 4)

    if paradigm in ("mtp3", "mtp7", "mtp3_w8", "mtp7_w8"):
        h = arch.hidden_size
        fc_params = h * (2 * h)  # hidden concat + norm proj
        lay_params = h * 4096 + 2 * h * 512 + 4096 * h + 3 * h * arch.draft_mtp_inter
        norm_p = 4 * h
        mult = 2 if "w8" in paradigm else 1
        fc_b = _quant_bytes(fc_params, False, "mxfp4") * mult
        lay_b = (_quant_bytes(lay_params, False, "mxfp4") + _quant_bytes(norm_p, True, "mxfp4")) * mult
        tot_b = fc_b + lay_b
        return DraftWeightBreakdown(
            paradigm=paradigm,
            footprint_mode=footprint_mode,
            total_mib=round(tot_b / MIB, 4),
            fc_mib=round(fc_b / MIB, 4),
            layer_mib=round(lay_b / MIB, 4),
            num_layers=1,
            raw_w4_body_mib=round((_quant_bytes(fc_params + lay_params, False, "raw_w4") * mult) / MIB, 4),
            int4_g128_body_mib=round((_quant_bytes(fc_params + lay_params, False, "int4_g128") * mult) / MIB, 4),
            mxfp4_body_mib=round(tot_b / MIB, 4),
            lm_head_mxfp4_mib=lm_mib,
            selector_codebook_w4_mib=0.0,
            is_mtp=True,
            is_self_spec=False,
        )

    # DFlash-6L (Qwen3.6) or DFlash2-5L (Qwen3-30B / Qwen4)
    is_6l = paradigm == "dflash_6l" or (arch.draft_dflash_layers >= 6)
    n_lay = 6 if (paradigm == "dflash_6l" and arch.draft_dflash_layers < 6) else max(1, arch.draft_dflash_layers)

    if (not is_6l) and n_lay == 5 and arch.hidden_size == 2048:
        if QWEN4_DFLASH2_SAFETENSORS.exists():
            with open(QWEN4_DFLASH2_SAFETENSORS, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hl).decode("utf-8"))
            tensors = {k: math.prod(v["shape"]) for k, v in hdr.items() if k != "__metadata__"}
        else:
            tensors = {
                "fc.weight": 20971520,
                "candidate_selector.predecessor_codebook": 63569920,
                "candidate_selector.successor_codebook": 63569920,
                "candidate_selector.hidden_projection.weight": 524288,
                "norm.weight": 20480,
            }
            for li in range(5):
                tensors[f"layers.{li}.lin"] = 49283072 + 17408
        tot_params = sum(tensors.values())
        sel_params = sum(p for k, p in tensors.items() if "codebook" in k)
        body_params = tot_params - sel_params
        raw_b = _quant_bytes(body_params, False, "raw_w4")
        g128_b = _quant_bytes(body_params, False, "int4_g128")
        mx_b = _quant_bytes(body_params, False, "mxfp4")
        sel_b = _quant_bytes(sel_params, False, "raw_w4")
        scheme_key = (
            "raw_w4" if footprint_mode == "raw_w4_real"
            else ("int4_g128" if footprint_mode == "int4_g128_real" else "mxfp4")
        )
        sel_tot_b = raw_b if scheme_key == "raw_w4" else (g128_b if scheme_key == "int4_g128" else mx_b)
        fc_params = tensors.get("fc.weight", 20971520)
        fc_b = _quant_bytes(fc_params, False, scheme_key)
        if footprint_mode == "legacy_192":
            return DraftWeightBreakdown(
                paradigm=paradigm, footprint_mode=footprint_mode,
                total_mib=128.0, fc_mib=10.6667, layer_mib=(128.0 - 10.6667) / 5.0, num_layers=5,
                raw_w4_body_mib=round(raw_b / MIB, 4), int4_g128_body_mib=round(g128_b / MIB, 4),
                mxfp4_body_mib=round(mx_b / MIB, 4), lm_head_mxfp4_mib=lm_mib,
                selector_codebook_w4_mib=round(sel_b / MIB, 4), is_mtp=False, is_self_spec=False,
            )
        return DraftWeightBreakdown(
            paradigm=paradigm,
            footprint_mode=footprint_mode,
            total_mib=round(sel_tot_b / MIB, 4),
            fc_mib=round(fc_b / MIB, 4),
            layer_mib=round(((sel_tot_b - fc_b) / 5.0) / MIB, 4),
            num_layers=5,
            raw_w4_body_mib=round(raw_b / MIB, 4),
            int4_g128_body_mib=round(g128_b / MIB, 4),
            mxfp4_body_mib=round(mx_b / MIB, 4),
            lm_head_mxfp4_mib=lm_mib,
            selector_codebook_w4_mib=round(sel_b / MIB, 4),
            is_mtp=False,
            is_self_spec=False,
        )

    if is_6l and QWEN36_DFLASH_SAFETENSORS.exists() and arch.draft_dflash_q_dim == 4096:
        with open(QWEN36_DFLASH_SAFETENSORS, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hl).decode("utf-8"))
        tensors = {k: math.prod(v["shape"]) for k, v in hdr.items() if k != "__metadata__"}
        groups: Dict[str, Tuple[int, int]] = {"fc_and_top_norms": (0, 0)}
        for li in range(6):
            groups[f"layer_{li}"] = (0, 0)
        for name, p in tensors.items():
            is_norm = "norm" in name
            bucket = "fc_and_top_norms"
            for li in range(6):
                if f"layers.{li}." in name:
                    bucket = f"layer_{li}"
                    break
            lp, np_cnt = groups[bucket]
            groups[bucket] = (lp, np_cnt + p) if is_norm else (lp + p, np_cnt)
        raw_t = g128_t = mx_t = fc_b = l0_b = 0
        scheme_key = "raw_w4" if footprint_mode == "raw_w4_real" else ("int4_g128" if footprint_mode == "int4_g128_real" else "mxfp4")
        for comp, (lp, np_cnt) in groups.items():
            rb = _quant_bytes(lp, False, "raw_w4") + _quant_bytes(np_cnt, True, "raw_w4")
            gb = _quant_bytes(lp, False, "int4_g128") + _quant_bytes(np_cnt, True, "int4_g128")
            mb = _quant_bytes(lp, False, "mxfp4") + _quant_bytes(np_cnt, True, "mxfp4")
            sel = _quant_bytes(lp, False, scheme_key) + _quant_bytes(np_cnt, True, scheme_key)
            raw_t += rb
            g128_t += gb
            mx_t += mb
            if comp == "fc_and_top_norms":
                fc_b = sel
            elif comp == "layer_0":
                l0_b = sel
        if footprint_mode == "legacy_192":
            return DraftWeightBreakdown(
                paradigm=paradigm, footprint_mode=footprint_mode,
                total_mib=192.0, fc_mib=16.0, layer_mib=29.3333, num_layers=6,
                raw_w4_body_mib=round(raw_t / MIB, 4), int4_g128_body_mib=round(g128_t / MIB, 4),
                mxfp4_body_mib=round(mx_t / MIB, 4), lm_head_mxfp4_mib=lm_mib,
                selector_codebook_w4_mib=0.0, is_mtp=False, is_self_spec=False,
            )
        tot_sel = fc_b + n_lay * l0_b
        return DraftWeightBreakdown(
            paradigm=paradigm,
            footprint_mode=footprint_mode,
            total_mib=round(tot_sel / MIB, 4),
            fc_mib=round(fc_b / MIB, 4),
            layer_mib=round(l0_b / MIB, 4),
            num_layers=n_lay,
            raw_w4_body_mib=round(raw_t / MIB, 4),
            int4_g128_body_mib=round(g128_t / MIB, 4),
            mxfp4_body_mib=round(mx_t / MIB, 4),
            lm_head_mxfp4_mib=lm_mib,
            selector_codebook_w4_mib=0.0,
            is_mtp=False,
            is_self_spec=False,
        )

    # Analytical 64B-aligned calculation (also matches verified DFlash2-5L 135.7890 MiB / Q36 195.5576 MiB)
    h = arch.hidden_size
    qd = arch.draft_dflash_q_dim
    kvd = arch.draft_dflash_kv_dim
    inter = arch.draft_dflash_inter
    taps = max(1, arch.draft_dflash_taps)
    fc_params = taps * h * h
    lay_lin_params = h * qd + 2 * h * kvd + qd * h + 3 * h * inter
    # Include projection norm (4352 params/layer on Q36; negligible BF16 overhead on DFlash2)
    lay_norm_params = 4352 if n_lay == 6 else 4096
    top_norm_params = 4096 if n_lay == 6 else 2048
    sel_cb_params = (2 * 63569920) if (n_lay == 5 and QWEN4_DFLASH2_SAFETENSORS.exists()) else 0

    scheme_key = "raw_w4" if footprint_mode == "raw_w4_real" else ("int4_g128" if footprint_mode == "int4_g128_real" else "mxfp4")
    fc_raw = _quant_bytes(fc_params, False, "raw_w4") + _quant_bytes(top_norm_params, True, "raw_w4")
    fc_g128 = _quant_bytes(fc_params, False, "int4_g128") + _quant_bytes(top_norm_params, True, "int4_g128")
    fc_mx = _quant_bytes(fc_params, False, "mxfp4") + _quant_bytes(top_norm_params, True, "mxfp4")

    l0_raw = _quant_bytes(lay_lin_params, False, "raw_w4") + _quant_bytes(lay_norm_params, True, "raw_w4")
    l0_g128 = _quant_bytes(lay_lin_params, False, "int4_g128") + _quant_bytes(lay_norm_params, True, "int4_g128")
    l0_mx = _quant_bytes(lay_lin_params, False, "mxfp4") + _quant_bytes(lay_norm_params, True, "mxfp4")

    if footprint_mode == "legacy_192":
        tot_mib = 192.0 if n_lay == 6 else 128.0
        fc_mib = 16.0 if n_lay == 6 else 10.6667
        lay_mib = (tot_mib - fc_mib) / float(n_lay)
    else:
        fc_b = _quant_bytes(fc_params, False, scheme_key) + _quant_bytes(top_norm_params, True, scheme_key)
        l0_b = _quant_bytes(lay_lin_params, False, scheme_key) + _quant_bytes(lay_norm_params, True, scheme_key)
        fc_mib = round(fc_b / MIB, 4)
        lay_mib = round(l0_b / MIB, 4)
        tot_mib = round((fc_b + n_lay * l0_b) / MIB, 4)

    return DraftWeightBreakdown(
        paradigm=paradigm,
        footprint_mode=footprint_mode,
        total_mib=tot_mib,
        fc_mib=fc_mib,
        layer_mib=lay_mib,
        num_layers=n_lay,
        raw_w4_body_mib=round((fc_raw + n_lay * l0_raw) / MIB, 4),
        int4_g128_body_mib=round((fc_g128 + n_lay * l0_g128) / MIB, 4),
        mxfp4_body_mib=round((fc_mx + n_lay * l0_mx) / MIB, 4),
        lm_head_mxfp4_mib=lm_mib,
        selector_codebook_w4_mib=round(_quant_bytes(sel_cb_params, False, "raw_w4") / MIB, 4),
        is_mtp=False,
        is_self_spec=False,
    )


def allocate_onchip_weight_pool(
    weight_pool_mib: float,
    allocation_policy: str,
    draft_exec_mode: str,
    draft_spec: DraftWeightBreakdown,
    expert_w4_mib: float = 1.5,
    probe_in_separate_pool: bool = True,
    probe_mib: float = 1.0,
    buf_tile_mib: Optional[float] = None,
) -> DraftPlacementPlan:
    """Partition fixed weight_pool_mib strictly across Draft, Hot Experts, and Staging Double-Buffers.

    Conservation invariant:
      draft_pinned_mib + hot_pinned_mib + staging_buffer_mib <= weight_pool_mib + 1e-6.
    """
    avail_mib = max(0.0, float(weight_pool_mib) - (0.0 if probe_in_separate_pool else probe_mib))
    draft_total_mib = float(draft_spec.total_mib)
    fc_mib = float(draft_spec.fc_mib)
    layer_mib = float(draft_spec.layer_mib)
    num_draft_layers = int(draft_spec.num_layers)

    if draft_total_mib <= 1e-6 or draft_exec_mode == "none" or allocation_policy == "hot_only":
        hot_slots = int(math.floor(avail_mib / max(1e-9, expert_w4_mib)))
        hot_pin = float(hot_slots) * expert_w4_mib
        draft_t = 0.0 if (draft_total_mib <= 1e-6 or draft_exec_mode == "none") else round(draft_total_mib, 4)
        return DraftPlacementPlan(
            draft_mib_total=draft_t,
            draft_pinned_mib=0.0,
            hot_pinned_mib=round(hot_pin, 4),
            staging_buffer_mib=0.0,
            unpinned_draft_mib=draft_t,
            pinned_fc=False,
            pinned_layer_count=0,
            hot_slots_count=hot_slots,
            allocation_policy=allocation_policy,
            draft_exec_mode=draft_exec_mode,
        )

    needs_staging = draft_exec_mode in ("double_buffer_pipeline_cim", "hierarchical_prefetch_cim")
    if buf_tile_mib is None:
        tile_half = 1.0 if avail_mib <= 16.0 else 2.0
    else:
        tile_half = float(buf_tile_mib)

    if draft_exec_mode == "full_pinned_cim" or (
        needs_staging and avail_mib >= draft_total_mib and allocation_policy in ("draft_first", "hybrid_knapsack")
    ):
        staging = 0.0
    elif needs_staging and draft_total_mib > max(0.0, avail_mib - 2.0 * tile_half):
        staging = min(avail_mib * 0.5, 2.0 * tile_half)
    else:
        staging = 0.0

    net_pin_budget = max(0.0, avail_mib - staging)

    if allocation_policy == "draft_first":
        draft_pin = min(net_pin_budget, draft_total_mib)
        hot_rem = max(0.0, net_pin_budget - draft_pin)
        hot_slots = int(math.floor(hot_rem / max(1e-9, expert_w4_mib)))
        hot_pin = float(hot_slots) * expert_w4_mib
    elif allocation_policy == "hot_first":
        hot_target = min(net_pin_budget, 128.0)
        hot_slots = int(math.floor(hot_target / max(1e-9, expert_w4_mib)))
        hot_pin = float(hot_slots) * expert_w4_mib
        draft_rem = max(0.0, net_pin_budget - hot_pin)
        draft_pin = min(draft_rem, draft_total_mib)
    elif allocation_policy == "hybrid_knapsack":
        if draft_exec_mode == "inplace_3dhb_dram_nmp":
            # fc.weight + Layer-0 slice dominate until avail > fc_mib + 12 MiB (where marginal hot cluster can fit)
            if net_pin_budget >= fc_mib + max(12.0, 8.0 * expert_w4_mib):
                hot_cap = min(32.0, net_pin_budget - fc_mib)
                hot_slots = int(math.floor(hot_cap / max(1e-9, expert_w4_mib)))
                hot_pin = float(hot_slots) * expert_w4_mib
                draft_pin = min(draft_total_mib, max(0.0, net_pin_budget - hot_pin))
            else:
                draft_pin = min(draft_total_mib, net_pin_budget)
                hot_slots = int(math.floor(max(0.0, net_pin_budget - draft_pin) / max(1e-9, expert_w4_mib)))
                hot_pin = float(hot_slots) * expert_w4_mib
        else:
            draft_pin = min(draft_total_mib, net_pin_budget)
            rem_hot = max(0.0, net_pin_budget - draft_pin)
            if draft_pin >= draft_total_mib - 1e-6 and staging > 0.0:
                staging = 0.0
                rem_hot = max(0.0, avail_mib - draft_pin)
            hot_slots = int(math.floor(rem_hot / max(1e-9, expert_w4_mib)))
            hot_pin = float(hot_slots) * expert_w4_mib
    else:
        raise ValueError(f"Unknown allocation_policy={allocation_policy}")

    if draft_pin >= draft_total_mib - 1e-6:
        draft_pin = draft_total_mib
        staging = 0.0

    unpinned = max(0.0, draft_total_mib - draft_pin)
    pinned_fc = draft_pin >= fc_mib - 1e-6
    rem_for_layers = max(0.0, draft_pin - fc_mib) if pinned_fc else 0.0
    pinned_layers = min(num_draft_layers, int(math.floor(rem_for_layers / max(1e-9, layer_mib))))

    return DraftPlacementPlan(
        draft_mib_total=round(draft_total_mib, 4),
        draft_pinned_mib=round(draft_pin, 4),
        hot_pinned_mib=round(hot_pin, 4),
        staging_buffer_mib=round(staging, 4),
        unpinned_draft_mib=round(unpinned, 4),
        pinned_fc=pinned_fc,
        pinned_layer_count=pinned_layers,
        hot_slots_count=hot_slots,
        allocation_policy=allocation_policy,
        draft_exec_mode=draft_exec_mode,
    )


class NMPDraftEvaluator:
    """Evaluates unpinned DFlash/DFlash2/MTP layers and fc projection on 16-ch 3D-HB DRAM-NMP."""

    def __init__(self, nmp_ev: H2NMPEvaluator, arch: ModelArchSpec = QWEN36_35B_SPEC, nmp_util_scale: float = 1.0) -> None:
        self.nmp_ev = nmp_ev
        self.arch = arch
        self.nmp_util_scale = max(0.1, float(nmp_util_scale))
        self._cache: Dict[Tuple[int, str, float, bool], Tuple[float, float]] = {}

    def eval_component(self, component: str, batch_w: int, is_mtp: bool = False) -> Tuple[float, float]:
        key = (int(batch_w), component, self.nmp_util_scale, bool(is_mtp))
        if key in self._cache:
            return self._cache[key]
        h = self.arch.hidden_size
        B = max(1, int(batch_w))
        B_nmp = self.nmp_ev.spec.nmp_channels
        if is_mtp:
            if component == "fc":
                shapes = [(B, 2 * h, h)]
            elif component == "layer":
                shapes = [(B, 4096, h), (B, 512, h), (B, 512, h), (B, h, 4096), (B, self.arch.draft_mtp_inter, h), (B, self.arch.draft_mtp_inter, h), (B, h, self.arch.draft_mtp_inter)]
            else:
                raise ValueError(component)
        else:
            if component == "fc":
                shapes = [(B, h, max(1, self.arch.draft_dflash_taps) * h)]
            elif component == "layer":
                qd = self.arch.draft_dflash_q_dim
                kvd = self.arch.draft_dflash_kv_dim
                inter = self.arch.draft_dflash_inter
                shapes = [(B, qd, h), (B, kvd, h), (B, kvd, h), (B, h, qd), (B, inter, h), (B, inter, h), (B, h, inter)]
            else:
                raise ValueError(component)
        tot_l = tot_e = 0.0
        for M, N, K in shapes:
            l1, e1 = self.nmp_ev._nmp_op_lat_en(B_nmp, M, N, K)
            tot_l += l1 / self.nmp_util_scale
            tot_e += e1
        if component == "layer":
            tot_l += float(B * 512) * 0.05
            tot_e += float(B * 32 * 512 * 128) * 0.25
        res = (tot_l, tot_e)
        self._cache[key] = res
        return res


class StreamingDraftModel:
    """Physical tile-level streaming, double-buffer, prefetch, and 16-ch DRAM-NMP draft evaluator."""

    def __init__(
        self,
        cim_ev: CIMSramEvaluator,
        nmp_ev: H2NMPEvaluator,
        arch: ModelArchSpec,
        draft_spec: DraftWeightBreakdown,
        nmp_draft_util: float = 1.0,
    ) -> None:
        self.cim_ev = cim_ev
        self.nmp_ev = nmp_ev
        self.arch = arch
        self.draft_spec = draft_spec
        self.nmp_draft = NMPDraftEvaluator(nmp_ev, arch, nmp_util_scale=nmp_draft_util)
        self._comp_cache: Dict[Tuple[int, str, str], Tuple[float, float]] = {}

    def _cim_comp_cost(self, width: int, component: str) -> Tuple[float, float]:
        p_name = self.draft_spec.paradigm
        key = (int(width), component, p_name)
        if key in self._comp_cache:
            return self._comp_cache[key]
        h = self.arch.hidden_size
        if self.draft_spec.is_mtp:
            B = 1
            is_w8 = "w8" in p_name
            l1_m = 2.0 if is_w8 else 1.0
            lat_m = 1.85 if is_w8 else 1.0
            if component == "fc":
                r = self.cim_ev.eval_proj(1, 2 * h, h)
                res = (lat_m * r.pinned_latency_ns, l1_m * r.pinned_l1_energy_pj + r.pinned_l2_energy_pj)
            elif component == "layer":
                projs = [
                    self.cim_ev.eval_proj(1, h, 4096),
                    self.cim_ev.eval_proj(1, h, 512),
                    self.cim_ev.eval_proj(1, h, 512),
                    self.cim_ev.eval_proj(1, 4096, h),
                    self.cim_ev.eval_proj(1, h, self.arch.draft_mtp_inter),
                    self.cim_ev.eval_proj(1, h, self.arch.draft_mtp_inter),
                    self.cim_ev.eval_proj(1, self.arch.draft_mtp_inter, h),
                ]
                lat = lat_m * sum(x.pinned_latency_ns for x in projs)
                en = sum(l1_m * x.pinned_l1_energy_pj + x.pinned_l2_energy_pj for x in projs)
                res = (lat, en)
            else:
                raise ValueError(component)
        else:
            B = max(1, int(width))
            if component == "fc":
                r = self.cim_ev.eval_proj(B, max(1, self.arch.draft_dflash_taps) * h, h)
                res = (r.pinned_latency_ns, r.pinned_total_energy_pj)
            elif component == "layer":
                qd = self.arch.draft_dflash_q_dim
                kvd = self.arch.draft_dflash_kv_dim
                inter = self.arch.draft_dflash_inter
                q = self.cim_ev.eval_proj(B, h, qd)
                k = self.cim_ev.eval_proj(B, h, kvd)
                v = self.cim_ev.eval_proj(B, h, kvd)
                o = self.cim_ev.eval_proj(B, qd, h)
                gu = self.cim_ev.eval_proj(B, h, inter)
                dn = self.cim_ev.eval_proj(B, inter, h)
                lat = q.pinned_latency_ns + k.pinned_latency_ns + v.pinned_latency_ns + o.pinned_latency_ns + 2.0 * gu.pinned_latency_ns + dn.pinned_latency_ns
                en = q.pinned_total_energy_pj + k.pinned_total_energy_pj + v.pinned_total_energy_pj + o.pinned_total_energy_pj + 2.0 * gu.pinned_total_energy_pj + dn.pinned_total_energy_pj
                res = (lat, en)
            else:
                raise ValueError(component)
        self._comp_cache[key] = res
        return res

    def eval_draft_body(
        self,
        width: int,
        plan: DraftPlacementPlan,
        stream_bw_gbps: float = 256.0,
        bus_efficiency: float = 0.85,
        cim_write_bw_gbps: float = 204.8,
        normal_prefetch_headroom_bytes: float = 0.0,
        f_cim_mhz: float = 400.0,
    ) -> DraftExecResult:
        B = max(1, int(width))
        if plan.draft_exec_mode == "none" or self.draft_spec.total_mib <= 1e-6:
            return DraftExecResult(
                width=B, draft_exec_mode="none",
                total_latency_ns=0.0, compute_latency_ns=0.0,
                bus_fetch_latency_ns=0.0, cim_write_latency_ns=0.0,
                exposed_stall_ns=0.0, prefetched_bytes=0.0,
                dram_bytes_transferred=0.0, normal_ch_bytes=0.0, nmp_ch_bytes=0.0,
                total_energy_pj=0.0, compute_energy_pj=0.0, dram_io_energy_pj=0.0, cim_write_energy_pj=0.0,
                uses_normal_bus=False, uses_nmp_channels=False,
            )

        is_mtp = self.draft_spec.is_mtp
        steps_mult = (3 if "3" in self.draft_spec.paradigm else 7) if is_mtp else 1
        eff_batch = 1 if is_mtp else B
        n_layers = max(1, self.draft_spec.num_layers)
        fc_mib = self.draft_spec.fc_mib
        layer_mib = self.draft_spec.layer_mib
        cim_scale = 400.0 / max(1.0, float(f_cim_mhz))

        fc_comp_l, fc_comp_e = self._cim_comp_cost(eff_batch, "fc")
        lay_comp_l, lay_comp_e = self._cim_comp_cost(eff_batch, "layer")
        fc_comp_l *= float(steps_mult) * cim_scale
        fc_comp_e *= float(steps_mult)
        lay_comp_l *= float(steps_mult) * cim_scale
        lay_comp_e *= float(steps_mult)
        full_cim_comp_l = fc_comp_l + n_layers * lay_comp_l
        full_cim_comp_e = fc_comp_e + n_layers * lay_comp_e

        unpinned_mib = max(0.0, self.draft_spec.total_mib - plan.draft_pinned_mib)
        if unpinned_mib <= 1e-6:
            return DraftExecResult(
                width=B, draft_exec_mode="full_pinned_cim",
                total_latency_ns=full_cim_comp_l, compute_latency_ns=full_cim_comp_l,
                bus_fetch_latency_ns=0.0, cim_write_latency_ns=0.0, exposed_stall_ns=0.0,
                prefetched_bytes=0.0, dram_bytes_transferred=0.0, normal_ch_bytes=0.0, nmp_ch_bytes=0.0,
                total_energy_pj=full_cim_comp_e, compute_energy_pj=full_cim_comp_e,
                dram_io_energy_pj=0.0, cim_write_energy_pj=0.0,
                uses_normal_bus=False, uses_nmp_channels=False,
            )

        if plan.draft_exec_mode == "full_pinned_cim":
            raise AssertionError(
                f"full_pinned_cim requires draft_pinned_mib >= {self.draft_spec.total_mib:.2f} MiB, "
                f"got {plan.draft_pinned_mib:.2f} MiB (unpinned={unpinned_mib:.2f} MiB)"
            )

        if plan.draft_exec_mode == "inplace_3dhb_dram_nmp":
            rem_pin = plan.draft_pinned_mib
            fc_pin_frac = min(1.0, rem_pin / max(1e-9, fc_mib)) if fc_mib > 0 else 1.0
            rem_pin = max(0.0, rem_pin - fc_pin_frac * fc_mib)
            fc_nmp_l, fc_nmp_e = self.nmp_draft.eval_component("fc", eff_batch, is_mtp=is_mtp)
            fc_nmp_l *= float(steps_mult)
            fc_nmp_e *= float(steps_mult)
            tot_l = fc_pin_frac * fc_comp_l + (1.0 - fc_pin_frac) * fc_nmp_l
            tot_e = fc_pin_frac * fc_comp_e + (1.0 - fc_pin_frac) * fc_nmp_e

            lay_nmp_l, lay_nmp_e = self.nmp_draft.eval_component("layer", eff_batch, is_mtp=is_mtp)
            lay_nmp_l *= float(steps_mult)
            lay_nmp_e *= float(steps_mult)
            for _ in range(n_layers):
                l_frac = min(1.0, rem_pin / max(1e-9, layer_mib)) if layer_mib > 0 else 1.0
                rem_pin = max(0.0, rem_pin - l_frac * layer_mib)
                tot_l += l_frac * lay_comp_l + (1.0 - l_frac) * lay_nmp_l
                tot_e += l_frac * lay_comp_e + (1.0 - l_frac) * lay_nmp_e

            act_bytes = float((steps_mult if is_mtp else B) * self.arch.hidden_size * 2 * (n_layers + 1))
            return DraftExecResult(
                width=B,
                draft_exec_mode="inplace_3dhb_dram_nmp",
                total_latency_ns=tot_l,
                compute_latency_ns=tot_l,
                bus_fetch_latency_ns=0.0,
                cim_write_latency_ns=0.0,
                exposed_stall_ns=0.0,
                prefetched_bytes=0.0,
                dram_bytes_transferred=act_bytes,
                normal_ch_bytes=0.0,
                nmp_ch_bytes=act_bytes,
                total_energy_pj=tot_e,
                compute_energy_pj=tot_e,
                dram_io_energy_pj=0.0,
                cim_write_energy_pj=0.0,
                uses_normal_bus=False,
                uses_nmp_channels=True,
            )

        # Streaming into Tier-0 CIM (serial / double-buffer / hierarchical-prefetch)
        rem_pin = plan.draft_pinned_mib
        components: List[Tuple[str, float, float, float]] = []
        fc_pin_f = min(1.0, rem_pin / max(1e-9, fc_mib)) if fc_mib > 0 else 1.0
        rem_pin = max(0.0, rem_pin - fc_pin_f * fc_mib)
        # If MTP exceeds pin+staging, unpinned bytes stream once per autoregressive step
        io_rep = float(steps_mult) if (is_mtp and unpinned_mib > max(0.0, plan.staging_buffer_mib)) else 1.0
        components.append(("fc", (1.0 - fc_pin_f) * fc_mib * io_rep, fc_comp_l, fc_comp_e))
        for li in range(n_layers):
            l_pin_f = min(1.0, rem_pin / max(1e-9, layer_mib)) if layer_mib > 0 else 1.0
            rem_pin = max(0.0, rem_pin - l_pin_f * layer_mib)
            components.append((f"layer_{li}", (1.0 - l_pin_f) * layer_mib * io_rep, lay_comp_l, lay_comp_e))

        unpinned_bytes_total = sum(u * MIB for _, u, _, _ in components)
        eff_bus_gbps = max(1e-9, float(stream_bw_gbps) * float(bus_efficiency))
        eff_write_gbps = max(1e-9, float(cim_write_bw_gbps))
        dram_io_pj_per_bit = 4.08 if stream_bw_gbps <= 64.0 else 2.68
        cim_write_pj_per_bit = 0.27

        bus_tot_ns = (unpinned_bytes_total / (eff_bus_gbps * 1e9)) * 1e9
        write_tot_ns = (unpinned_bytes_total / (eff_write_gbps * 1e9)) * 1e9
        dram_io_pj = (unpinned_bytes_total * 8.0) * dram_io_pj_per_bit
        cim_write_pj = (unpinned_bytes_total * 8.0) * cim_write_pj_per_bit

        if plan.draft_exec_mode == "serial_stream_cim":
            tot_l = full_cim_comp_l + bus_tot_ns + write_tot_ns
            exposed = bus_tot_ns + write_tot_ns
            prefetched_b = 0.0
        elif plan.draft_exec_mode in ("double_buffer_pipeline_cim", "hierarchical_prefetch_cim"):
            tile_half = max(0.5, plan.staging_buffer_mib * 0.5) if plan.staging_buffer_mib > 0 else 2.0
            tiles: List[Tuple[float, float]] = []
            for _cname, u_mib, c_ns, _ in components:
                if u_mib <= 1e-9:
                    tiles.append((0.0, c_ns))
                else:
                    n_t = max(1, int(math.ceil(u_mib / tile_half)))
                    b_per_t = (u_mib * MIB) / float(n_t)
                    c_per_t = c_ns / float(n_t)
                    for _ in range(n_t):
                        tiles.append((b_per_t, c_per_t))

            prefetched_b = 0.0
            max_pref_bytes = (
                min(float(normal_prefetch_headroom_bytes), tile_half * MIB, unpinned_bytes_total)
                if (plan.draft_exec_mode == "hierarchical_prefetch_cim" and normal_prefetch_headroom_bytes > 0.0)
                else 0.0
            )
            bus_free_ns = comp_free_ns = 0.0
            bank_busy_until = [0.0, 0.0]
            pref_rem = max_pref_bytes
            for t_idx, (t_bytes, t_comp_ns) in enumerate(tiles):
                if t_bytes <= 1e-6:
                    comp_free_ns += t_comp_ns
                    continue
                bank_i = t_idx & 1
                used_pref = min(t_bytes, pref_rem)
                pref_rem -= used_pref
                prefetched_b += used_pref
                rem_t_bytes = t_bytes - used_pref
                t_bus_ns = (rem_t_bytes / (eff_bus_gbps * 1e9)) * 1e9
                t_wr_ns = (t_bytes / (eff_write_gbps * 1e9)) * 1e9
                load_start = max(bus_free_ns, bank_busy_until[bank_i])
                load_dur = max(t_bus_ns, t_wr_ns) if rem_t_bytes > 0 else t_wr_ns
                load_done_ns = load_start + load_dur
                bus_free_ns = load_done_ns
                comp_start = max(comp_free_ns, load_done_ns)
                comp_end = comp_start + t_comp_ns
                comp_free_ns = comp_end
                bank_busy_until[bank_i] = comp_end
            tot_l = comp_free_ns
            exposed = max(0.0, tot_l - full_cim_comp_l)
        else:
            raise ValueError(f"Unsupported draft_exec_mode={plan.draft_exec_mode}")

        norm_b = unpinned_bytes_total if stream_bw_gbps <= 64.0 else 0.0
        nmp_b = 0.0 if stream_bw_gbps <= 64.0 else unpinned_bytes_total
        return DraftExecResult(
            width=B,
            draft_exec_mode=plan.draft_exec_mode,
            total_latency_ns=tot_l,
            compute_latency_ns=full_cim_comp_l,
            bus_fetch_latency_ns=bus_tot_ns,
            cim_write_latency_ns=write_tot_ns,
            exposed_stall_ns=exposed,
            prefetched_bytes=prefetched_b,
            dram_bytes_transferred=unpinned_bytes_total,
            normal_ch_bytes=norm_b,
            nmp_ch_bytes=nmp_b,
            total_energy_pj=full_cim_comp_e + dram_io_pj + cim_write_pj,
            compute_energy_pj=full_cim_comp_e,
            dram_io_energy_pj=dram_io_pj,
            cim_write_energy_pj=cim_write_pj,
            uses_normal_bus=(norm_b > 0.0),
            uses_nmp_channels=(nmp_b > 0.0),
        )


def compute_physical_area_and_static_power(
    profile_name: str,
    pinned_weight_mib: float,
    probe_mib: float = 1.0,
    state_sram_mib: float = 24.0,
    has_gdn: bool = True,
    gdn_logic_mm2_override: Optional[float] = None,
    use_morph_tx_ctrl: bool = False,
    gdn_sram_port_mode: str = "banked_1r1w",
    probe_in_6t_sram: bool = False,
    hot_sram_mode: str = "cim",
    gdn_lane_scale: float = 1.0,
    mxfp6_unpack_logic: bool = False,
    nmp_channels: int = 16,
) -> Dict[str, float]:
    """Compute realistic silicon area, port-multiplied SRAM area, static leakage, and 3-clock bounds."""
    profile = DENSITY_PROFILES[profile_name]
    if hot_sram_mode == "conventional_6t_mac":
        # Conventional 6T SRAM weight storage + dedicated digital MAC vector array (no analog/bitcell CIM)
        cim_area = float(max(0.0, pinned_weight_mib)) * profile.sram6t_mm2_per_mib
        digital_mac_mm2 = (3.20 if pinned_weight_mib > 0.0 else 0.0) * (0.25 if profile.process_nm == 7 else 1.0)
        cim_static_density = profile.sram_static_mw_per_mib
    else:
        cim_area = float(max(0.0, pinned_weight_mib)) * profile.cim_mm2_per_mib
        digital_mac_mm2 = 0.0
        cim_static_density = profile.cim_static_mw_per_mib

    if probe_in_6t_sram:
        # 1 MiB 6T SRAM + synthesized digital INT8x4 probe MAC (0.0151 mm2 @ 28nm OpenSTA)
        probe_area = float(max(0.0, probe_mib)) * profile.sram6t_mm2_per_mib + (0.0151 if probe_mib > 0.0 else 0.0)
        probe_static_density = profile.sram_static_mw_per_mib
    else:
        probe_area = float(max(0.0, probe_mib)) * profile.probe_mm2_per_mib
        probe_static_density = profile.cim_static_mw_per_mib

    port_mult_map = {
        "banked_1r1w": 1.12,        # 32 interleaved pseudo-1R1W 6T subbanks (+12% banking/mux periphery)
        "dp_8t_1r1w": 1.35,         # True dual-port 8T 1R1W macro (+35% cell/bitline area)
        "single_port_1rw_6t": 1.0,  # Baseline single-port 1RW 6T macro (half effective R+W throughput)
    }
    if gdn_sram_port_mode not in port_mult_map:
        raise ValueError(f"Unsupported gdn_sram_port_mode={gdn_sram_port_mode}")
    port_mult = port_mult_map[gdn_sram_port_mode] if has_gdn else 1.0
    sram_area = float(max(0.0, state_sram_mib)) * profile.sram6t_mm2_per_mib * port_mult

    ctrl_area = (profile.ctrl_rtl_mm2 * 0.629) if use_morph_tx_ctrl else profile.ctrl_rtl_mm2
    if not has_gdn:
        gdn_area = 0.0
    else:
        gdn_base = profile.gdn_1024lane_mm2 if gdn_logic_mm2_override is None else float(gdn_logic_mm2_override)
        unpack_extra = (0.18 if profile.process_nm == 28 else 0.04) if mxfp6_unpack_logic else 0.0
        gdn_area = (gdn_base * float(gdn_lane_scale) + unpack_extra) * (1.309 if use_morph_tx_ctrl else 1.0)
    extra_nmp_ch = max(0, int(nmp_channels) - 16)
    nmp_ch_area_delta = extra_nmp_ch * (1.20 if profile.process_nm == 28 else 0.35)
    sub_total = cim_area + digital_mac_mm2 + probe_area + sram_area + profile.base_logic_mm2 + nmp_ch_area_delta + gdn_area + ctrl_area
    global_ov = sub_total * profile.global_overhead_frac
    total_area = sub_total + global_ov

    cim_static_mw = float(max(0.0, pinned_weight_mib)) * cim_static_density + float(max(0.0, probe_mib)) * probe_static_density
    sram_static_mw = float(max(0.0, state_sram_mib)) * profile.sram_static_mw_per_mib
    logic_static_mw = cim_static_mw + sram_static_mw + profile.logic_static_mw + extra_nmp_ch * 1.5
    full_pkg_static_mw = logic_static_mw + profile.dram_background_mw + extra_nmp_ch * 18.75

    return {
        "profile_name": profile.name,
        "process_nm": float(profile.process_nm),
        "cim_weight_area_mm2": round(cim_area + digital_mac_mm2, 3),
        "digital_mac_area_mm2": round(digital_mac_mm2, 3),
        "probe_area_mm2": round(probe_area, 3),
        "state_sram_area_mm2": round(sram_area, 3),
        "sram_port_mult": round(port_mult, 3),
        "base_logic_mm2": round(profile.base_logic_mm2, 3),
        "gdn_engine_mm2": round(gdn_area, 4),
        "ctrl_rtl_mm2": round(ctrl_area, 4),
        "global_overhead_mm2": round(global_ov, 3),
        "total_area_mm2": round(total_area, 3),
        "logic_static_power_w": round(logic_static_mw / 1000.0, 5),
        "dram_bg_power_w": round(profile.dram_background_mw / 1000.0, 5),
        "pkg_static_power_w": round(full_pkg_static_mw / 1000.0, 5),
        "f_ctrl_mhz": profile.f_ctrl_mhz,
        "f_cim_mhz": profile.f_cim_mhz,
        "f_nmp_gdn_mhz": profile.f_nmp_gdn_mhz,
    }


def max_weight_pool_for_area_budget(
    profile_name: str,
    target_die_mm2: float = 331.02,
    state_sram_mib: float = 24.0,
    probe_mib: float = 1.0,
    has_gdn: bool = True,
) -> float:
    p = DENSITY_PROFILES[profile_name]
    fixed_core = p.base_logic_mm2 + (p.gdn_1024lane_mm2 if has_gdn else 0.0) + p.ctrl_rtl_mm2
    pre_overhead = target_die_mm2 / (1.0 + p.global_overhead_frac)
    rem = pre_overhead - fixed_core - state_sram_mib * p.sram6t_mm2_per_mib - probe_mib * p.probe_mm2_per_mib
    return max(0.0, rem / max(1e-6, p.cim_mm2_per_mib))

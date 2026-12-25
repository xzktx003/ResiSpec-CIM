#!/usr/bin/env python3
"""Run unified ResiSpec-CIM v5.0 experiments (Exp 1..9) under physically recalibrated contracts.

Default primary substrate (P1, non-silicon model estimate):
  - Process/Density: EvaCIM_SCR32_28nm (3.9349 mm2/MiB CIM, 2.6899 mm2/MiB 6T, +15% routing)
  - On-chip CIM Weight Pool: 18.0 MiB (17.01 MiB DFlash fc pinned + remaining for Layer-0/hot slots;
    Clover self-speculative allocates all 18.0 MiB to 12 hot experts) + 24.0 MiB 6T State/KV + 1.0 MiB Probe
  - Draft Execution Mode: inplace_3dhb_dram_nmp (fc pinned in Tier-0 CIM; unpinned draft layers execute
    in-place across 16-ch 3D-HB DRAM-NMP @ 256 GB/s with zero off-chip CIM weight-write overhead)
  - 3 Clock Domains: 250 MHz RTL ctrl (12.0 ns) / 400 MHz CIM (204.8 GB/s write cap) / 500 MHz NMP+GDN
  - Explicit Static Leakage + 300 mW 3D-HB DRAM standby power included in mJ/tok, tok/J, and avg W.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from resispec_sim.macro_models import (
    CLOVER_35B_SPEC,
    FINE_64E_SPEC,
    MIXTRAL_8X7B_SPEC,
    ModelArchSpec,
    QWEN36_35B_SPEC,
    QWEN3_30B_A3B_SPEC,
)
from resispec_sim.physical_draft_hierarchy import (
    DENSITY_PROFILES,
    StreamingDraftModel,
    audit_draft_safetensors,
    compute_physical_area_and_static_power,
    max_weight_pool_for_area_budget,
)
from resispec_sim.ra_prism_scheduler import TIERS_8WAY
from resispec_sim.simulator import bootstrap_micro_and_macro_ci
from resispec_sim.v50_unified_sim import (
    RAPRISMv5HardwareController,
    V50SimulationResult,
    V50SystemConfig,
    V50UnifiedSimulator,
    eval_v50_gdn_commit,
    load_yosys_v50_params,
)

RESULTS_DIR = ROOT / "results/v50"
BENCH_JSON = ROOT / "data/consolidated_spec_benchmarks.json"
PROBE_SUMMARY_JSON = ROOT / "results/real_probe_training_summary.json"
EXP_B_LIVE_JSON = ROOT / "results/v05/exp_b_real_model_tiebreak_quality.json"

Q36_TRACE = ROOT / "data/real_coupled_dflash_qwen36_35b.npz"
Q30_TRACE = ROOT / "data/real_coupled_dflash_qwen3_30b.npz"
CLOVER_TRACE = ROOT / "data/moe_router_traces_clover35b.npz"
TOP12_Q36_TRACE = ROOT / "data/v05_top12_qwen36_35b.npz"
TOP12_Q30_TRACE = ROOT / "data/v05_top12_qwen3_30b_a3b.npz"

NUM_WORKERS = min(32, max(4, (os.cpu_count() or 8)))
_FORK_SIMS: Dict[str, V50UnifiedSimulator] = {}
_FORK_SPLIT_BASE: Optional[Tuple[V50UnifiedSimulator, V50SystemConfig, V50SystemConfig, V50SystemConfig, str]] = None


def _round_dict(d: Dict[str, float], ndigits: int = 4) -> Dict[str, float]:
    return {str(k): round(float(v), ndigits) for k, v in d.items()}


def _result_summary(r: V50SimulationResult) -> Dict[str, Any]:
    return {
        "config_name": r.config_name,
        "dataset_name": r.dataset_name,
        "total_tokens": int(r.total_tokens),
        "total_rounds": int(r.total_rounds),
        "total_proposed_tokens": int(r.total_proposed_tokens),
        "total_latency_ms": round(r.total_latency_ms, 4),
        "total_energy_mj": round(r.total_energy_mj, 4),
        "throughput_tok_s": round(r.throughput_tok_s, 3),
        "energy_per_tok_mj": round(r.energy_per_tok_mj, 5),
        "dynamic_energy_mj_tok": round(r.dynamic_energy_mj_tok, 5),
        "tok_per_j": round(r.tok_per_j, 3),
        "avg_power_w": round(r.avg_power_w, 4),
        "dynamic_avg_power_w": round(r.dynamic_avg_power_w, 4),
        "logic_static_power_w": round(r.logic_static_power_w, 5),
        "pkg_static_power_w": round(r.pkg_static_power_w, 5),
        "edp_mj_s_per_tok2": round(r.edp_mj_s_per_tok2, 8),
        "mean_accept_len": round(r.mean_accept_len, 4),
        "mean_verify_width": round(r.mean_verify_width, 4),
        "hot_hit_rate": round(r.hot_hit_rate, 4),
        "cold_experts_per_layer_round": round(r.cold_experts_per_layer_round, 4),
        "wasted_cold_experts_per_round": round(r.wasted_cold_experts_per_round, 4),
        "mean_max_bank_depth": round(r.mean_max_bank_depth, 4),
        "spilled_cold_experts_per_layer_round": round(r.spilled_cold_experts_per_layer_round, 4),
        "dual_homed_dispatches_per_round": round(r.dual_homed_dispatches_per_round, 4),
        "area_mm2": round(r.area_mm2, 4),
        "area_efficiency_tps_per_mm2": round(r.area_efficiency_tps_per_mm2, 4),
        "density_profile": r.density_profile,
        "draft_exec_mode": r.draft_exec_mode,
        "weight_pool_mib": round(r.weight_pool_mib, 3),
        "draft_pinned_mib": round(r.draft_pinned_mib, 4),
        "hot_pinned_mib": round(r.hot_pinned_mib, 4),
        "staging_buffer_mib": round(r.staging_buffer_mib, 4),
        "unpinned_draft_mib": round(r.unpinned_draft_mib, 4),
        "exposed_stream_wait_ms": round(r.exposed_stream_wait_ms, 4),
        "dram_bytes_per_round": round(r.dram_bytes_per_round, 1),
        "gdn_mode": r.gdn_mode,
        "gdn_sram_port_mode": r.gdn_sram_port_mode,
        "gdn_mean_passes": round(r.gdn_mean_passes, 4),
        "gdn_mean_raw_commit_us": round(r.gdn_mean_raw_commit_us, 4),
        "gdn_mean_exposed_us": round(r.gdn_mean_exposed_us, 4),
        "gdn_exposed_p50_us": round(r.gdn_exposed_p50_us, 4),
        "gdn_exposed_p95_us": round(r.gdn_exposed_p95_us, 4),
        "gdn_exposed_p99_us": round(r.gdn_exposed_p99_us, 4),
        "gdn_exposed_max_us": round(r.gdn_exposed_max_us, 4),
        "gdn_exposed_nonzero_pct": round(r.gdn_exposed_nonzero_pct, 2),
        "gdn_partial_share_pct": round(r.gdn_partial_share_pct, 2),
        "tiebreak_eps": round(r.tiebreak_eps, 4),
        "tiebreak_swap_pct": round(r.tiebreak_swap_pct, 4),
        "energy_breakdown_mj": _round_dict(r.energy_breakdown_mj, 5),
        "per_workload_tps": _round_dict(r.per_workload_tps, 2),
        "selected_widths_hist": {str(k): int(v) for k, v in sorted(r.selected_widths_hist.items())},
        "per_workload_width_hist": {
            wl: {str(k): int(v) for k, v in sorted(h.items())}
            for wl, h in r.per_workload_width_hist.items()
        },
        "lambda_q8_trace_summary": {
            "count": len(r.lambda_q8_trace),
            "first_5": [round(float(x), 2) for x in r.lambda_q8_trace[:5]],
            "last_5": [round(float(x), 2) for x in r.lambda_q8_trace[-5:]],
            "mean": round(float(np.mean(r.lambda_q8_trace)), 2) if r.lambda_q8_trace else 0.0,
        },
    }


def _cfg_signature(
    sim_tag: str,
    cfg: V50SystemConfig,
    accept_mode: str,
    entropy_alpha: float = 0.25,
    eval_calib: bool = False,
) -> Tuple[Any, ...]:
    d = asdict(cfg)
    d.pop("name", None)
    return (
        sim_tag,
        accept_mode,
        round(entropy_alpha, 4),
        bool(eval_calib),
        tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in d.items())),
    )


def _fork_eval_worker(job: Tuple[Tuple[Any, ...], str, V50SystemConfig, str, float, bool]) -> Tuple[Tuple[Any, ...], V50SimulationResult]:
    sig, sim_tag, cfg, accept_mode, entropy_alpha, eval_calib = job
    res = _FORK_SIMS[sim_tag].evaluate_v50(
        cfg,
        accept_mode=accept_mode,
        eval_calib_instead_of_test=eval_calib,
        entropy_alpha=entropy_alpha,
    )
    return sig, res


class CachedV50Runner:
    """De-duplicate and fork-parallelize V50UnifiedSimulator evaluations across Exp 1..9."""

    def __init__(self, consolidated: Dict[str, Any]) -> None:
        self.consolidated = consolidated
        self.sims: Dict[str, V50UnifiedSimulator] = {
            "q36": V50UnifiedSimulator(QWEN36_35B_SPEC, Q36_TRACE, consolidated_benchmarks=consolidated, dataset_label="Qwen3.6-35B-A3B"),
            "q30": V50UnifiedSimulator(QWEN3_30B_A3B_SPEC, Q30_TRACE, consolidated_benchmarks=consolidated, dataset_label="Qwen3-30B-A3B"),
            "clover": V50UnifiedSimulator(CLOVER_35B_SPEC, CLOVER_TRACE, consolidated_benchmarks=consolidated, dataset_label="Clover-35B-A3B"),
            "top12_q36": V50UnifiedSimulator(QWEN36_35B_SPEC, top12_path=TOP12_Q36_TRACE, consolidated_benchmarks=consolidated, dataset_label="Qwen3.6-35B-Top12"),
            "top12_q30": V50UnifiedSimulator(QWEN3_30B_A3B_SPEC, top12_path=TOP12_Q30_TRACE, consolidated_benchmarks=consolidated, dataset_label="Qwen3-30B-Top12"),
        }
        self._cache: Dict[Tuple[Any, ...], V50SimulationResult] = {}

    def warm(self, jobs: List[Tuple[str, V50SystemConfig, str, float, bool]]) -> None:
        global _FORK_SIMS
        unique: Dict[Tuple[Any, ...], Tuple[Tuple[Any, ...], str, V50SystemConfig, str, float, bool]] = {}
        for sim_tag, cfg, amode, alpha, eval_cal in jobs:
            sig = _cfg_signature(sim_tag, cfg, amode, alpha, eval_cal)
            if sig not in self._cache and sig not in unique:
                unique[sig] = (sig, sim_tag, cfg, amode, alpha, eval_cal)
        if not unique:
            return
        items = list(unique.values())
        if len(items) == 1:
            sig, res = _fork_eval_worker(items[0]) if _FORK_SIMS else (
                items[0][0],
                self.sims[items[0][1]].evaluate_v50(
                    items[0][2], accept_mode=items[0][3],
                    eval_calib_instead_of_test=items[0][5], entropy_alpha=items[0][4],
                ),
            )
            self._cache[sig] = res
            return
        _FORK_SIMS = self.sims
        n_proc = min(NUM_WORKERS, len(items))
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=n_proc) as pool:
            for sig, res in pool.map(_fork_eval_worker, items):
                self._cache[sig] = res

    def run(
        self,
        sim_tag: str,
        cfg: V50SystemConfig,
        accept_mode: str,
        entropy_alpha: float = 0.25,
        eval_calib_instead_of_test: bool = False,
    ) -> V50SimulationResult:
        sig = _cfg_signature(sim_tag, cfg, accept_mode, entropy_alpha, eval_calib_instead_of_test)
        if sig in self._cache:
            cached = self._cache[sig]
            if cached.config_name == cfg.name:
                return cached
            dup = V50SimulationResult(**asdict(cached))
            dup.config_name = cfg.name
            return dup
        res = self.sims[sim_tag].evaluate_v50(
            cfg,
            accept_mode=accept_mode,
            eval_calib_instead_of_test=eval_calib_instead_of_test,
            entropy_alpha=entropy_alpha,
        )
        self._cache[sig] = res
        return res


def _ours_base(
    spec: ModelArchSpec,
    name: str,
    scheduler_policy: str = "ra_prism_lat",
    gdn_state_mode: str = "rankk_fp8_24mb_async",
    spill: int = 2,
    probe_quant: str = "w4a8",
    weight_pool_mib: float = 18.0,
    density_profile: str = "EvaCIM_SCR32_28nm",
    allocation_policy: str = "hybrid_knapsack",
    draft_exec_mode: str = "inplace_3dhb_dram_nmp",
    stream_bw_gbps: float = 256.0,
    **overrides: Any,
) -> V50SystemConfig:
    draft_p = "dflash_6l" if spec.num_gdn_layers > 0 else "dflash2"
    params: Dict[str, Any] = dict(
        name=name,
        macro_key="MXFP-CIM@ISSCC26",
        density_profile=density_profile,
        use_physical_pool=True,
        weight_pool_mib=weight_pool_mib,
        allocation_policy=allocation_policy,
        draft_exec_mode=draft_exec_mode,
        stream_bw_gbps=stream_bw_gbps,
        bus_efficiency=0.85,
        cim_write_bw_gbps=204.8,
        include_static_power=True,
        draft_paradigm=draft_p,
        max_draft_w=16,
        tiers=TIERS_8WAY,
        pinning_policy="entropy_nonuniform",
        bank_policy="po2_coact_graph_coloring",
        shadow_replication_ratio=0.25,
        spill_budget=spill,
        scheduler_policy=scheduler_policy,
        use_dual_mode_gdn_sram=(spec.num_gdn_layers > 0 or spec.num_attn_layers > 0),
        gdn_state_mode=gdn_state_mode if spec.num_gdn_layers > 0 else "offchip_dram",
        probe_quant_mode=probe_quant,
        probe_recall=0.82,
        use_uq816_ctrl=True,
        tiebreak_eps=0.0,
    )
    params.update(overrides)
    return V50SystemConfig(**params)


def _fair_static_w8(
    spec: ModelArchSpec,
    name: str = "B4a++: Static-W8-Strongest",
    gdn_state_mode: str = "rankk_fp8_24mb_async",
    weight_pool_mib: float = 18.0,
    **overrides: Any,
) -> V50SystemConfig:
    draft_p = "dflash_6l" if spec.num_gdn_layers > 0 else "dflash2"
    params: Dict[str, Any] = dict(
        name=name,
        macro_key="MXFP-CIM@ISSCC26",
        density_profile="EvaCIM_SCR32_28nm",
        use_physical_pool=True,
        weight_pool_mib=weight_pool_mib,
        allocation_policy="hybrid_knapsack",
        draft_exec_mode="inplace_3dhb_dram_nmp",
        stream_bw_gbps=256.0,
        bus_efficiency=0.85,
        cim_write_bw_gbps=204.8,
        include_static_power=True,
        draft_paradigm=draft_p,
        max_draft_w=16,
        tiers=TIERS_8WAY,
        pinning_policy="entropy_nonuniform",
        bank_policy="po2_coact_graph_coloring",
        shadow_replication_ratio=0.25,
        spill_budget=2,
        scheduler_policy="static",
        static_width=8,
        use_dual_mode_gdn_sram=(spec.num_gdn_layers > 0 or spec.num_attn_layers > 0),
        gdn_state_mode=gdn_state_mode if spec.num_gdn_layers > 0 else "offchip_dram",
        use_uq816_ctrl=False,
        tiebreak_eps=0.0,
    )
    params.update(overrides)
    return V50SystemConfig(**params)


def _ar_fair_samehw(spec: ModelArchSpec, name: str = "B1+: AR-Fair-SameHW") -> V50SystemConfig:
    return V50SystemConfig(
        name=name,
        macro_key="MXFP-CIM@ISSCC26",
        density_profile="EvaCIM_SCR32_28nm",
        use_physical_pool=True,
        weight_pool_mib=18.0,
        allocation_policy="hybrid_knapsack",
        draft_exec_mode="none",
        stream_bw_gbps=256.0,
        bus_efficiency=0.85,
        include_static_power=True,
        draft_paradigm="none",
        max_draft_w=1,
        pinning_policy="entropy_nonuniform",
        bank_policy="po2_coact_graph_coloring",
        shadow_replication_ratio=0.25,
        spill_budget=2,
        use_dual_mode_gdn_sram=(spec.num_gdn_layers > 0 or spec.num_attn_layers > 0),
        gdn_state_mode="rankk_fp8_24mb_async" if spec.num_gdn_layers > 0 else "offchip_dram",
        scheduler_policy="ar",
        tiers=TIERS_8WAY,
        use_uq816_ctrl=False,
    )


def _save_json(name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def run_exp1(runner: CachedV50Runner, yosys_v50: Dict[str, Any], probe_summary: Dict[str, Any]) -> Dict[str, Any]:
    print("[Exp 1] Draft weights audit, P1 NMP-Draft vs MTP/Clover & Rank-k GDN commit...", flush=True)
    q36_sim = runner.sims["q36"]
    nmp_ev = q36_sim._get_nmp_eval(16, 4, 16.0)
    cim_ev = q36_sim._get_cim_eval("MXFP-CIM@ISSCC26", 16.0, 16)
    proj = yosys_v50["gdn_commit_1024lane_4cluster_projection"]

    # Grounded safetensors weight breakdown
    weight_ledger = {
        "dflash_6l_qwen36": asdict(audit_draft_safetensors("dflash_6l", QWEN36_35B_SPEC)),
        "dflash2_5l_qwen3_30b": asdict(audit_draft_safetensors("dflash2", QWEN3_30B_A3B_SPEC)),
        "mtp3_w4": asdict(audit_draft_safetensors("mtp3", QWEN36_35B_SPEC)),
        "mtp7_w8": asdict(audit_draft_safetensors("mtp7_w8", QWEN36_35B_SPEC)),
        "clover_self_coreset": asdict(audit_draft_safetensors("clover_self_coreset", CLOVER_35B_SPEC)),
    }

    # P1 physical NMP-draft step latency at W=16 as async overlap window
    cfg_p1_ref = _ours_base(QWEN36_35B_SPEC, "Ref-P1")
    plan_p1 = cfg_p1_ref.resolve_placement_plan(QWEN36_35B_SPEC)
    dr16 = StreamingDraftModel(
        cim_ev=cim_ev,
        nmp_ev=nmp_ev,
        arch=QWEN36_35B_SPEC,
        draft_spec=audit_draft_safetensors("dflash_6l", QWEN36_35B_SPEC),
    ).eval_draft_body(
        width=16,
        plan=plan_p1,
        stream_bw_gbps=cfg_p1_ref.stream_bw_gbps,
        bus_efficiency=cfg_p1_ref.bus_efficiency,
        cim_write_bw_gbps=cfg_p1_ref.cim_write_bw_gbps,
        normal_prefetch_headroom_bytes=0.0,
        f_cim_mhz=DENSITY_PROFILES[cfg_p1_ref.density_profile].f_cim_mhz,
    )
    draft_overlap_ns = float(dr16.compute_latency_ns)

    gdn_modes = [
        "offchip_dram",
        "seq_sram_24mb",
        "rankk_fp8_24mb_sync",
        "rankk_fp8_24mb_async",
        "rankk_mxfp6_24mb_async",
        "rankk_fp8_dual33mb_sync",
    ]
    k_sweep: Dict[str, List[Dict[str, Any]]] = {m: [] for m in gdn_modes}
    for m in gdn_modes:
        ov = draft_overlap_ns if m.endswith("_async") else 0.0
        for k in range(1, 17):
            lat_ns, en_pj, passes = eval_v50_gdn_commit(m, 30, 16, k, yosys_v50, nmp_ev, draft_overlap_ns=ov)
            raw_ns, _, _ = eval_v50_gdn_commit(m, 30, 16, k, yosys_v50, nmp_ev, draft_overlap_ns=0.0)
            k_sweep[m].append({
                "k_acc": k,
                "passes": int(passes),
                "raw_commit_us": round(raw_ns / 1000.0, 4),
                "exposed_commit_us": round(lat_ns / 1000.0, 4),
                "energy_uj": round(en_pj / 1e6, 4),
            })

    # Warm all Exp 1 sims in parallel
    cfgs_exp1: List[Tuple[str, V50SystemConfig, str, float, bool]] = []
    gdn_cfgs = [_ours_base(QWEN36_35B_SPEC, f"GDN-{m}", gdn_state_mode=m) for m in gdn_modes]
    for c in gdn_cfgs:
        cfgs_exp1.append(("q36", c, "qwen36_dflash_b16", 0.25, False))

    cfg_ar = V50SystemConfig(
        name="AR (Base-NoSpec)", draft_paradigm="none", max_draft_w=1, pinning_policy="none",
        bank_policy="modulo_default", use_dual_mode_gdn_sram=False, scheduler_policy="ar",
        tiers=TIERS_8WAY, weight_pool_mib=0.0, include_static_power=True,
    )
    cfg_ar_f = _ar_fair_samehw(QWEN36_35B_SPEC, "AR-Fair-SameHW")
    cfg_mtp3 = _ours_base(QWEN36_35B_SPEC, "MTP-3-W4 (P1 18MB NMP)", draft_paradigm="mtp3", scheduler_policy="static", static_width=4, max_draft_w=4, tiers=TIERS_8WAY)
    cfg_mtp7 = _ours_base(QWEN36_35B_SPEC, "MTP-7-W8 (P1 18MB NMP)", draft_paradigm="mtp7", scheduler_policy="static", static_width=8, max_draft_w=8, tiers=TIERS_8WAY)
    cfg_df6 = _ours_base(QWEN36_35B_SPEC, "DFlash-6L (Qwen3.6 P1)")
    cfg_df5_q30 = _ours_base(QWEN3_30B_A3B_SPEC, "DFlash2-5L (Qwen3-30B P1)")
    cfg_cl_ex = _ours_base(CLOVER_35B_SPEC, "Clover-35B-Exact (Self-Draft P1)", draft_paradigm="clover_self_coreset", probe_quant="synthetic")
    cfg_cl_th = _ours_base(CLOVER_35B_SPEC, "Clover-35B-Thr0.6 (Self-Draft P1)", draft_paradigm="clover_self_coreset", probe_quant="synthetic")

    paradigm_jobs = [
        ("q36", cfg_ar, "qwen36_dflash_b16"),
        ("q36", cfg_ar_f, "qwen36_dflash_b16"),
        ("q36", cfg_mtp3, "qwen36_dflash_b16"),
        ("q36", cfg_mtp7, "qwen36_dflash_b16"),
        ("q36", cfg_df6, "qwen36_dflash_b16"),
        ("q30", cfg_df5_q30, "qwen3_30b_dflash_b16"),
        ("clover", cfg_cl_ex, "clover_exact"),
        ("clover", cfg_cl_th, "clover_thr"),
    ]
    for st, c, am in paradigm_jobs:
        cfgs_exp1.append((st, c, am, 0.25, False))
    runner.warm(cfgs_exp1)

    e2e_gdn_q36: List[Dict[str, Any]] = []
    for c in gdn_cfgs:
        r = runner.run("q36", c, "qwen36_dflash_b16")
        s = _result_summary(r)
        s["gdn_rollback_energy_pct"] = round(100.0 * r.energy_breakdown_mj["gdn_state_rollback"] / max(1e-12, r.total_energy_mj), 3)
        e2e_gdn_q36.append(s)

    paradigm_rows = [_result_summary(runner.run(st, c, am)) for st, c, am in paradigm_jobs]
    b = runner.consolidated
    payload = {
        "draft_weight_safetensors_ledger": weight_ledger,
        "gdn_physics_exact": proj,
        "draft_step_overlap_ns": round(draft_overlap_ns, 3),
        "partial_accept_k_sweep": k_sweep,
        "e2e_gdn_commit_modes_q36": e2e_gdn_q36,
        "draft_paradigm_comparison": paradigm_rows,
        "coupled_trace_empirical_summary": {
            "qwen36_35b_dflash6l": probe_summary.get("qwen36_35b", {}),
            "qwen3_30b_dflash2": probe_summary.get("qwen3_30b_a3b", {}),
            "qwen4_256e_paired": b.get("qwen4_35b_256_paired", {}),
            "clover_35b_2063": b.get("clover_35b_2063", {}),
        },
    }
    return _save_json("exp1_draft_paradigm_and_gdn_physics.json", payload)


def _trace_skew_stats(sim: V50UnifiedSimulator, name: str) -> Dict[str, Any]:
    assert sim.top8_ids is not None and sim.token_is_calib is not None
    ids_eval = sim.top8_ids[~sim.token_is_calib]
    n_tok, n_layers, _ = ids_eval.shape
    per_layer_top10, per_layer_top25, per_layer_top50 = [], [], []
    top10_n = max(1, int(round(0.10 * sim.num_experts)))
    top25_n = max(1, int(round(0.25 * sim.num_experts)))
    top50_n = max(1, int(round(0.50 * sim.num_experts)))
    for l in range(n_layers):
        cnt = np.bincount(ids_eval[:, l, :].ravel(), minlength=sim.num_experts).astype(np.float64)
        cnt_sorted = np.sort(cnt)[::-1]
        tot = max(1.0, float(cnt_sorted.sum()))
        per_layer_top10.append(float(cnt_sorted[:top10_n].sum() / tot))
        per_layer_top25.append(float(cnt_sorted[:top25_n].sum() / tot))
        per_layer_top50.append(float(cnt_sorted[:top50_n].sum() / tot))
    return {
        "model": name,
        "num_eval_tokens": int(n_tok),
        "num_layers": int(n_layers),
        "num_experts": int(sim.num_experts),
        "top10pct_mass_mean": round(float(np.mean(per_layer_top10)), 4),
        "top25pct_mass_mean": round(float(np.mean(per_layer_top25)), 4),
        "top50pct_mass_mean": round(float(np.mean(per_layer_top50)), 4),
        "top25pct_mass_min_layer": round(float(np.min(per_layer_top25)), 4),
        "top25pct_mass_max_layer": round(float(np.max(per_layer_top25)), 4),
        "per_layer_top25pct_mass": [round(x, 4) for x in per_layer_top25],
    }


def run_exp2(runner: CachedV50Runner, probe_summary: Dict[str, Any]) -> Dict[str, Any]:
    print("[Exp 2] MoE locality, real W4A8 probes, and Po2 bank-conflict stats under P1...", flush=True)
    skew = {
        "qwen36_35b": _trace_skew_stats(runner.sims["q36"], "Qwen3.6-35B-A3B"),
        "qwen3_30b": _trace_skew_stats(runner.sims["q30"], "Qwen3-30B-A3B"),
        "clover_35b": _trace_skew_stats(runner.sims["clover"], "Clover-35B-A3B"),
    }
    policies = [
        ("Modulo-Default (Spill=0)", "modulo_default", 0.0, 0),
        ("CoactGraph-NoShadow (Spill=0)", "coact_graph_coloring", 0.0, 0),
        ("Po2-Shadow25%-Spill0", "po2_coact_graph_coloring", 0.25, 0),
        ("Po2-Shadow25%-Spill2 (Ours)", "po2_coact_graph_coloring", 0.25, 2),
        ("Po2-Shadow50%-Spill2", "po2_coact_graph_coloring", 0.50, 2),
    ]
    jobs: List[Tuple[str, V50SystemConfig, str, float, bool]] = []
    meta: List[Tuple[str, str, V50SystemConfig, str]] = []
    for sim_tag, spec, amode in [
        ("q36", QWEN36_35B_SPEC, "qwen36_dflash_b16"),
        ("q30", QWEN3_30B_A3B_SPEC, "qwen3_30b_dflash_b16"),
        ("clover", CLOVER_35B_SPEC, "clover_exact"),
    ]:
        dp = "clover_self_coreset" if sim_tag == "clover" else ("dflash_6l" if spec.num_gdn_layers > 0 else "dflash2")
        for label, bp, sh, sp in policies:
            cfg = _ours_base(
                spec,
                f"{sim_tag}:{label}",
                draft_paradigm=dp,
                bank_policy=bp,
                shadow_replication_ratio=sh,
                spill_budget=sp,
                probe_quant="synthetic" if sim_tag == "clover" else "w4a8",
            )
            jobs.append((sim_tag, cfg, amode, 0.25, False))
            meta.append((sim_tag, amode, cfg, label))
    runner.warm(jobs)

    bank_rows: List[Dict[str, Any]] = []
    for sim_tag, amode, cfg, label in meta:
        s = _result_summary(runner.run(sim_tag, cfg, amode))
        s["policy_label"] = label
        bank_rows.append(s)

    return _save_json("exp2_moe_locality_and_w4a8_probes.json", {
        "moe_routing_skew_3models": skew,
        "w4a8_probe_heldout_metrics": {
            "qwen36_35b": probe_summary.get("qwen36_35b", {}).get("probe_summary", {}),
            "qwen3_30b_a3b": probe_summary.get("qwen3_30b_a3b", {}).get("probe_summary", {}),
        },
        "bank_conflict_and_spill_ablation": bank_rows,
    })


def _fork_split51_worker(s_idx: int) -> Tuple[float, float, float]:
    assert _FORK_SPLIT_BASE is not None
    sim_q36, cfg_ours, cfg_b4pp, cfg_wstar = _FORK_SPLIT_BASE[:4]
    amode = _FORK_SPLIT_BASE[4]
    n_seqs = int(len(sim_q36.seq_len))
    rng = np.random.default_rng(5050 + s_idx * 101)
    perm = rng.permutation(n_seqs)
    cal_m = np.zeros(n_seqs, dtype=bool)
    cal_m[perm[: n_seqs // 2]] = True
    ev_m = ~cal_m
    ro = sim_q36.evaluate_v50(cfg_ours, accept_mode=amode, calib_seq_mask=cal_m, eval_seq_mask=ev_m)
    rb = sim_q36.evaluate_v50(cfg_b4pp, accept_mode=amode, calib_seq_mask=cal_m, eval_seq_mask=ev_m)
    rw = sim_q36.evaluate_v50(cfg_wstar, accept_mode=amode, calib_seq_mask=cal_m, eval_seq_mask=ev_m)
    return (
        ro.throughput_tok_s / max(1e-9, rb.throughput_tok_s),
        ro.throughput_tok_s / max(1e-9, rw.throughput_tok_s),
        100.0 * (rb.energy_per_tok_mj - ro.energy_per_tok_mj) / max(1e-9, rb.energy_per_tok_mj),
    )


def _eval_model_suite(
    runner: CachedV50Runner,
    sim_tag: str,
    spec: ModelArchSpec,
    amode: str,
    is_clover: bool = False,
) -> Dict[str, Any]:
    dp = "clover_self_coreset" if is_clover else ("dflash_6l" if spec.num_gdn_layers > 0 else "dflash2")
    pq = "synthetic" if is_clover else "w4a8"
    gdn_on = "rankk_fp8_24mb_async" if spec.num_gdn_layers > 0 else "offchip_dram"

    # Calibrate optimal static width W* on split-calib set
    base_static_ref = _fair_static_w8(spec, "tmp_wstar", gdn_state_mode=gdn_on, draft_paradigm=dp)
    # Parallel pre-warm all TIERS_8WAY for calibration
    cal_jobs = [
        (sim_tag, V50SystemConfig(**{**base_static_ref.__dict__, "name": f"cal_w{w}", "static_width": int(w)}), amode, 0.25, True)
        for w in TIERS_8WAY
        if int(w) <= (8 if dp == "dflash2" and spec.draft_dflash_layers == 5 else 16)
    ]
    runner.warm(cal_jobs)
    best_w, best_tps = 8, -1.0
    for _, cfg_c, am, al, ec in cal_jobs:
        rc = runner.run(sim_tag, cfg_c, am, al, ec)
        if rc.throughput_tok_s > best_tps:
            best_tps = rc.throughput_tok_s
            best_w = int(cfg_c.static_width)

    configs: List[V50SystemConfig] = [
        V50SystemConfig(
            name="B1: AR (Static-W1)", macro_key="MXFP-CIM@ISSCC26", draft_paradigm="none", max_draft_w=1,
            pinning_policy="none", bank_policy="modulo_default", use_dual_mode_gdn_sram=False,
            scheduler_policy="ar", tiers=TIERS_8WAY, weight_pool_mib=0.0, include_static_power=True, use_uq816_ctrl=False,
        ),
        _ar_fair_samehw(spec, "B1+: AR-Fair-SameHW"),
        V50SystemConfig(
            name="B2: Naive-Static-W8", macro_key="MXFP-CIM@ISSCC26", density_profile="EvaCIM_SCR32_28nm",
            use_physical_pool=True, weight_pool_mib=18.0, allocation_policy="hybrid_knapsack",
            draft_exec_mode="inplace_3dhb_dram_nmp", include_static_power=True,
            draft_paradigm=dp, max_draft_w=16, pinning_policy="none", bank_policy="modulo_default",
            use_dual_mode_gdn_sram=False, gdn_state_mode="offchip_dram", scheduler_policy="static", static_width=8,
            tiers=TIERS_8WAY, use_uq816_ctrl=False,
        ),
        V50SystemConfig(
            name="B3: AccelCIM-LRU-Reload", macro_key="MXFP-CIM@ISSCC26", density_profile="EvaCIM_SCR32_28nm",
            use_physical_pool=True, weight_pool_mib=18.0, allocation_policy="hybrid_knapsack",
            draft_exec_mode="inplace_3dhb_dram_nmp", include_static_power=True,
            draft_paradigm=dp, max_draft_w=16, pinning_policy="lru_reload", bank_policy="modulo_default",
            use_dual_mode_gdn_sram=False, gdn_state_mode="offchip_dram", scheduler_policy="static", static_width=8,
            tiers=TIERS_8WAY, use_uq816_ctrl=False,
        ),
        V50SystemConfig(
            name="B4a: Static-W8-Mod-SeqGDN", macro_key="MXFP-CIM@ISSCC26", density_profile="EvaCIM_SCR32_28nm",
            use_physical_pool=True, weight_pool_mib=18.0, allocation_policy="hybrid_knapsack",
            draft_exec_mode="inplace_3dhb_dram_nmp", include_static_power=True,
            draft_paradigm=dp, max_draft_w=16, pinning_policy="uniform_topk", bank_policy="modulo_default",
            use_dual_mode_gdn_sram=(spec.num_gdn_layers > 0 or spec.num_attn_layers > 0),
            gdn_state_mode="seq_sram_24mb" if spec.num_gdn_layers > 0 else "offchip_dram",
            scheduler_policy="static", static_width=8, tiers=TIERS_8WAY, use_uq816_ctrl=False,
        ),
        V50SystemConfig(
            name="B4a+: Static-W8+RankK-GDN", macro_key="MXFP-CIM@ISSCC26", density_profile="EvaCIM_SCR32_28nm",
            use_physical_pool=True, weight_pool_mib=18.0, allocation_policy="hybrid_knapsack",
            draft_exec_mode="inplace_3dhb_dram_nmp", include_static_power=True,
            draft_paradigm=dp, max_draft_w=16, pinning_policy="uniform_topk", bank_policy="modulo_default",
            use_dual_mode_gdn_sram=(spec.num_gdn_layers > 0 or spec.num_attn_layers > 0), gdn_state_mode=gdn_on,
            scheduler_policy="static", static_width=8, tiers=TIERS_8WAY, use_uq816_ctrl=False,
        ),
        _fair_static_w8(spec, "B4a++: Static-W8-Strongest", gdn_state_mode=gdn_on, draft_paradigm=dp),
        _fair_static_w8(spec, "B4*: Static-W*-Recalibrated", gdn_state_mode=gdn_on, draft_paradigm=dp, static_width=best_w),
        _fair_static_w8(spec, "B4b: Static-W16-Strongest", gdn_state_mode=gdn_on, draft_paradigm=dp, static_width=16),
        _fair_static_w8(spec, "B5: AdaEDL-Strongest", gdn_state_mode=gdn_on, draft_paradigm=dp, scheduler_policy="adaedl"),
        _fair_static_w8(spec, "B6: EVICT-Thresh", gdn_state_mode=gdn_on, draft_paradigm=dp, scheduler_policy="evict"),
        _fair_static_w8(spec, "B7: Fine-PRISM-8T", gdn_state_mode=gdn_on, draft_paradigm=dp, scheduler_policy="fine_prism"),
        _fair_static_w8(spec, "B8: Vanilla-PRISM-4T", gdn_state_mode=gdn_on, draft_paradigm=dp, scheduler_policy="vanilla_prism_onchip", tiers=(2, 4, 8, 16)),
        _fair_static_w8(spec, "B9: D-Spark", gdn_state_mode=gdn_on, draft_paradigm=dp, pinning_policy="entropy_nonuniform", scheduler_policy="dspark"),
        _ours_base(
            spec, "S1: Stress-12p5MB-64GBs-Serial", scheduler_policy="ra_prism_lat",
            gdn_state_mode=gdn_on, draft_paradigm=dp, probe_quant=pq,
            weight_pool_mib=12.5, allocation_policy="draft_first" if not is_clover else "hot_only",
            draft_exec_mode="serial_stream_cim" if not is_clover else "inplace_3dhb_dram_nmp",
            stream_bw_gbps=64.0,
        ),
        _ours_base(
            spec, "Ours-v5.0-Frugal32", scheduler_policy="ra_prism_lat",
            gdn_state_mode=gdn_on, draft_paradigm=dp, probe_quant=pq,
            weight_pool_mib=32.0, allocation_policy="hybrid_knapsack", draft_exec_mode="inplace_3dhb_dram_nmp",
        ),
        _ours_base(
            spec, "Ours-v5.0-P2-32MB-DB256", scheduler_policy="ra_prism_lat",
            gdn_state_mode=gdn_on, draft_paradigm=dp, probe_quant=pq,
            weight_pool_mib=32.0, allocation_policy="draft_first" if not is_clover else "hot_only",
            draft_exec_mode="double_buffer_pipeline_cim" if not is_clover else "inplace_3dhb_dram_nmp",
            stream_bw_gbps=256.0,
        ),
        _ours_base(
            spec, "Ours-v5.0-P3-7nm-320MB", scheduler_policy="ra_prism_lat",
            gdn_state_mode=gdn_on, draft_paradigm=dp, probe_quant=pq,
            density_profile="CoPackaged_7nm_Tier0", weight_pool_mib=320.0,
            allocation_policy="draft_first" if not is_clover else "hot_only",
            draft_exec_mode="full_pinned_cim" if not is_clover else "inplace_3dhb_dram_nmp",
            stream_bw_gbps=512.0,
        ),
        _ours_base(spec, "Ours-v5.0-Lat (FP8-Exact)", scheduler_policy="ra_prism_lat", gdn_state_mode=gdn_on, draft_paradigm=dp, probe_quant=pq),
        _ours_base(spec, "Ours-v5.0-EDP (FP8-Exact)", scheduler_policy="ra_prism_edp", gdn_state_mode=gdn_on, draft_paradigm=dp, probe_quant=pq),
        _ours_base(spec, "Ours-v5.0-Energy (FP8-Exact)", scheduler_policy="ra_prism_energy", gdn_state_mode=gdn_on, draft_paradigm=dp, spill=0, probe_quant=pq),
    ]
    if spec.num_gdn_layers > 0:
        configs.append(_ours_base(spec, "Ours-v5.0-MXFP6-Lat", scheduler_policy="ra_prism_lat", gdn_state_mode="rankk_mxfp6_24mb_async", draft_paradigm=dp, probe_quant=pq))
        configs.append(_ours_base(spec, "Ours-v5.0-Dual33-Sync", scheduler_policy="ra_prism_lat", gdn_state_mode="rankk_fp8_dual33mb_sync", draft_paradigm=dp, probe_quant=pq))

    runner.warm([(sim_tag, c, amode, 0.25, False) for c in configs])
    res_map: Dict[str, V50SimulationResult] = {}
    rows: List[Dict[str, Any]] = []
    for cfg in configs:
        r = runner.run(sim_tag, cfg, amode)
        res_map[cfg.name] = r
        row = _result_summary(r)
        if cfg.name == "B4*: Static-W*-Recalibrated":
            row["calibrated_w_star"] = best_w
        rows.append(row)

    r_ar = res_map["B1: AR (Static-W1)"]
    r_ar_fair = res_map["B1+: AR-Fair-SameHW"]
    r_b4pp = res_map["B4a++: Static-W8-Strongest"]
    r_wstar = res_map["B4*: Static-W*-Recalibrated"]
    r_b4p = res_map["B4a+: Static-W8+RankK-GDN"]
    r_fp = res_map["B7: Fine-PRISM-8T"]
    r_lat = res_map["Ours-v5.0-Lat (FP8-Exact)"]
    r_edp = res_map["Ours-v5.0-EDP (FP8-Exact)"]
    r_eng = res_map["Ours-v5.0-Energy (FP8-Exact)"]
    r_frug = res_map["Ours-v5.0-Frugal32"]
    r_p2 = res_map["Ours-v5.0-P2-32MB-DB256"]
    r_p3 = res_map["Ours-v5.0-P3-7nm-320MB"]

    cis = {
        "ours_lat_vs_ar_speedup": bootstrap_micro_and_macro_ci(r_lat, r_ar, "speedup", n_boot=2000),
        "ours_lat_vs_ar_energy_red_pct": bootstrap_micro_and_macro_ci(r_lat, r_ar, "energy_red_pct", n_boot=2000),
        "ours_lat_vs_ar_fair_speedup": bootstrap_micro_and_macro_ci(r_lat, r_ar_fair, "speedup", n_boot=2000),
        "ours_lat_vs_ar_fair_energy_red_pct": bootstrap_micro_and_macro_ci(r_lat, r_ar_fair, "energy_red_pct", n_boot=2000),
        "ours_lat_vs_b4pp_speedup": bootstrap_micro_and_macro_ci(r_lat, r_b4pp, "speedup", n_boot=2000),
        "ours_lat_vs_b4pp_energy_red_pct": bootstrap_micro_and_macro_ci(r_lat, r_b4pp, "energy_red_pct", n_boot=2000),
        "ours_lat_vs_b4pp_edp_ratio": bootstrap_micro_and_macro_ci(r_lat, r_b4pp, "edp_ratio", n_boot=2000),
        "ours_lat_vs_wstar_speedup": bootstrap_micro_and_macro_ci(r_lat, r_wstar, "speedup", n_boot=2000),
        "ours_lat_vs_wstar_energy_red_pct": bootstrap_micro_and_macro_ci(r_lat, r_wstar, "energy_red_pct", n_boot=2000),
        "ours_lat_vs_fine_prism_speedup": bootstrap_micro_and_macro_ci(r_lat, r_fp, "speedup", n_boot=2000),
        "ours_lat_vs_b4p_speedup": bootstrap_micro_and_macro_ci(r_lat, r_b4p, "speedup", n_boot=2000),
        "ours_edp_vs_b4pp_edp_ratio": bootstrap_micro_and_macro_ci(r_edp, r_b4pp, "edp_ratio", n_boot=2000),
        "ours_eng_vs_b4pp_energy_red_pct": bootstrap_micro_and_macro_ci(r_eng, r_b4pp, "energy_red_pct", n_boot=2000),
        "ours_frug_vs_ar_speedup": bootstrap_micro_and_macro_ci(r_frug, r_ar, "speedup", n_boot=2000),
        "ours_frug_vs_b4pp_speedup": bootstrap_micro_and_macro_ci(r_frug, r_b4pp, "speedup", n_boot=2000),
        "ours_p2_vs_ar_fair_speedup": bootstrap_micro_and_macro_ci(r_p2, r_ar_fair, "speedup", n_boot=2000),
        "ours_p3_vs_ar_fair_speedup": bootstrap_micro_and_macro_ci(r_p3, r_ar_fair, "speedup", n_boot=2000),
    }
    if "Ours-v5.0-MXFP6-Lat" in res_map:
        r_mx = res_map["Ours-v5.0-MXFP6-Lat"]
        cis["ours_mxfp6_vs_ar_speedup"] = bootstrap_micro_and_macro_ci(r_mx, r_ar, "speedup", n_boot=2000)
        cis["ours_mxfp6_vs_ar_fair_speedup"] = bootstrap_micro_and_macro_ci(r_mx, r_ar_fair, "speedup", n_boot=2000)
        cis["ours_mxfp6_vs_b4pp_speedup"] = bootstrap_micro_and_macro_ci(r_mx, r_b4pp, "speedup", n_boot=2000)

    return {"calibrated_w_star": best_w, "configs": rows, "paired_bootstrap_cis": cis}


def run_exp3(runner: CachedV50Runner) -> Dict[str, Any]:
    global _FORK_SPLIT_BASE
    print("[Exp 3] Unified 3-model E2E evaluation + 51-seed CI under P1/P2/P3/S1...", flush=True)
    q36_suite = _eval_model_suite(runner, "q36", QWEN36_35B_SPEC, "qwen36_dflash_b16", is_clover=False)
    q30_suite = _eval_model_suite(runner, "q30", QWEN3_30B_A3B_SPEC, "qwen3_30b_dflash_b16", is_clover=False)
    clover_suite = _eval_model_suite(runner, "clover", CLOVER_35B_SPEC, "clover_exact", is_clover=True)

    sim_q36 = runner.sims["q36"]
    cfg_ours = _ours_base(QWEN36_35B_SPEC, "Ours-Split")
    cfg_b4pp = _fair_static_w8(QWEN36_35B_SPEC, "B4a++-Split")
    w_star_q36 = int(q36_suite["calibrated_w_star"])
    cfg_wstar = _fair_static_w8(QWEN36_35B_SPEC, "WStar-Split", static_width=w_star_q36)

    _FORK_SPLIT_BASE = (sim_q36, cfg_ours, cfg_b4pp, cfg_wstar, "qwen36_dflash_b16")
    with mp.get_context("fork").Pool(processes=NUM_WORKERS) as pool:
        split_out = pool.map(_fork_split51_worker, list(range(51)))

    arr_r = np.array([x[0] for x in split_out], dtype=np.float64)
    arr_rw = np.array([x[1] for x in split_out], dtype=np.float64)
    arr_e = np.array([x[2] for x in split_out], dtype=np.float64)
    seed51_stats = {
        "n_splits": 51,
        "calibrated_w_star": w_star_q36,
        "speedup_vs_b4pp": {
            "min": round(float(arr_r.min()), 4),
            "p5": round(float(np.percentile(arr_r, 5)), 4),
            "median": round(float(np.median(arr_r)), 4),
            "mean": round(float(arr_r.mean()), 4),
            "p95": round(float(np.percentile(arr_r, 95)), 4),
            "max": round(float(arr_r.max()), 4),
            "win_fraction": round(float(np.mean(arr_r > 1.0)), 4),
        },
        "speedup_vs_wstar": {
            "min": round(float(arr_rw.min()), 4),
            "p5": round(float(np.percentile(arr_rw, 5)), 4),
            "median": round(float(np.median(arr_rw)), 4),
            "mean": round(float(arr_rw.mean()), 4),
            "p95": round(float(np.percentile(arr_rw, 95)), 4),
            "max": round(float(arr_rw.max()), 4),
            "win_fraction": round(float(np.mean(arr_rw > 1.0)), 4),
        },
        "energy_red_pct_vs_b4pp": {
            "min": round(float(arr_e.min()), 3),
            "median": round(float(np.median(arr_e)), 3),
            "mean": round(float(arr_e.mean()), 3),
            "max": round(float(arr_e.max()), 3),
            "win_fraction": round(float(np.mean(arr_e > 0.0)), 4),
        },
    }

    return _save_json("exp3_main_e2e_unified_3models.json", {
        "qwen36_35b_a3b": q36_suite,
        "qwen3_30b_a3b": q30_suite,
        "clover_35b_a3b": clover_suite,
        "seed51_holdout_validation_q36": seed51_stats,
    })


def run_exp4(runner: CachedV50Runner) -> Dict[str, Any]:
    print("[Exp 4] 16-step P1 waterfall, uQ8.16 proof & 16-item falsification ledger...", flush=True)

    waterfall_cfgs_q36 = [
        V50SystemConfig(name="01_AR_NoSpec", draft_paradigm="none", max_draft_w=1, pinning_policy="none", bank_policy="modulo_default", use_dual_mode_gdn_sram=False, scheduler_policy="ar", tiers=TIERS_8WAY, weight_pool_mib=0.0, include_static_power=True, use_uq816_ctrl=False),
        _ar_fair_samehw(QWEN36_35B_SPEC, "01b_AR_Fair_SameHW"),
        _ours_base(QWEN36_35B_SPEC, "02_S1_12p5MB_64GBs_Serial", weight_pool_mib=12.5, allocation_policy="draft_first", draft_exec_mode="serial_stream_cim", stream_bw_gbps=64.0),
        _ours_base(QWEN36_35B_SPEC, "03_S1_12p5MB_64GBs_DB", weight_pool_mib=12.5, allocation_policy="draft_first", draft_exec_mode="double_buffer_pipeline_cim", stream_bw_gbps=64.0),
        V50SystemConfig(name="04_P1_18MB_NMPDraft_NaiveW8", density_profile="EvaCIM_SCR32_28nm", use_physical_pool=True, weight_pool_mib=18.0, allocation_policy="hybrid_knapsack", draft_exec_mode="inplace_3dhb_dram_nmp", include_static_power=True, draft_paradigm="dflash_6l", max_draft_w=16, pinning_policy="none", bank_policy="modulo_default", use_dual_mode_gdn_sram=False, gdn_state_mode="offchip_dram", scheduler_policy="static", static_width=8, tiers=TIERS_8WAY, use_uq816_ctrl=False),
        V50SystemConfig(name="05_+EntropyHot_W4A8Probe", density_profile="EvaCIM_SCR32_28nm", use_physical_pool=True, weight_pool_mib=18.0, allocation_policy="hybrid_knapsack", draft_exec_mode="inplace_3dhb_dram_nmp", include_static_power=True, draft_paradigm="dflash_6l", max_draft_w=16, pinning_policy="entropy_nonuniform", bank_policy="modulo_default", use_dual_mode_gdn_sram=False, gdn_state_mode="offchip_dram", scheduler_policy="static", static_width=8, tiers=TIERS_8WAY, probe_quant_mode="w4a8", use_uq816_ctrl=False),
        V50SystemConfig(name="06_+SeqSRAM_24MB_GDN", density_profile="EvaCIM_SCR32_28nm", use_physical_pool=True, weight_pool_mib=18.0, allocation_policy="hybrid_knapsack", draft_exec_mode="inplace_3dhb_dram_nmp", include_static_power=True, draft_paradigm="dflash_6l", max_draft_w=16, pinning_policy="entropy_nonuniform", bank_policy="modulo_default", use_dual_mode_gdn_sram=True, gdn_state_mode="seq_sram_24mb", scheduler_policy="static", static_width=8, tiers=TIERS_8WAY, probe_quant_mode="w4a8", use_uq816_ctrl=False),
        V50SystemConfig(name="07_+RankK_FP8_Sync", density_profile="EvaCIM_SCR32_28nm", use_physical_pool=True, weight_pool_mib=18.0, allocation_policy="hybrid_knapsack", draft_exec_mode="inplace_3dhb_dram_nmp", include_static_power=True, draft_paradigm="dflash_6l", max_draft_w=16, pinning_policy="entropy_nonuniform", bank_policy="modulo_default", use_dual_mode_gdn_sram=True, gdn_state_mode="rankk_fp8_24mb_sync", scheduler_policy="static", static_width=8, tiers=TIERS_8WAY, probe_quant_mode="w4a8", use_uq816_ctrl=False),
        V50SystemConfig(name="08_+RankK_FP8_Async", density_profile="EvaCIM_SCR32_28nm", use_physical_pool=True, weight_pool_mib=18.0, allocation_policy="hybrid_knapsack", draft_exec_mode="inplace_3dhb_dram_nmp", include_static_power=True, draft_paradigm="dflash_6l", max_draft_w=16, pinning_policy="entropy_nonuniform", bank_policy="modulo_default", use_dual_mode_gdn_sram=True, gdn_state_mode="rankk_fp8_24mb_async", scheduler_policy="static", static_width=8, tiers=TIERS_8WAY, probe_quant_mode="w4a8", use_uq816_ctrl=False),
        V50SystemConfig(name="09_+Po2_Shadow25pct", density_profile="EvaCIM_SCR32_28nm", use_physical_pool=True, weight_pool_mib=18.0, allocation_policy="hybrid_knapsack", draft_exec_mode="inplace_3dhb_dram_nmp", include_static_power=True, draft_paradigm="dflash_6l", max_draft_w=16, pinning_policy="entropy_nonuniform", bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=0, use_dual_mode_gdn_sram=True, gdn_state_mode="rankk_fp8_24mb_async", scheduler_policy="static", static_width=8, tiers=TIERS_8WAY, probe_quant_mode="w4a8", use_uq816_ctrl=False),
        V50SystemConfig(name="10_+NormalCh_Spill2(B4a++)", density_profile="EvaCIM_SCR32_28nm", use_physical_pool=True, weight_pool_mib=18.0, allocation_policy="hybrid_knapsack", draft_exec_mode="inplace_3dhb_dram_nmp", include_static_power=True, draft_paradigm="dflash_6l", max_draft_w=16, pinning_policy="entropy_nonuniform", bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2, use_dual_mode_gdn_sram=True, gdn_state_mode="rankk_fp8_24mb_async", scheduler_policy="static", static_width=8, tiers=TIERS_8WAY, probe_quant_mode="w4a8", use_uq816_ctrl=False),
        _ours_base(QWEN36_35B_SPEC, "11_+RAPRISM_uQ8.8", use_uq816_ctrl=False),
        _ours_base(QWEN36_35B_SPEC, "12_+RAPRISM_uQ8.16_250MHz(Ours-P1-Lat)", use_uq816_ctrl=True),
        _ours_base(QWEN36_35B_SPEC, "13_+RAPRISM_MXFP6_Async(P1)", gdn_state_mode="rankk_mxfp6_24mb_async", use_uq816_ctrl=True),
        _ours_base(QWEN36_35B_SPEC, "14_Ours-P2_32MB_DB256", weight_pool_mib=32.0, allocation_policy="draft_first", draft_exec_mode="double_buffer_pipeline_cim", stream_bw_gbps=256.0, use_uq816_ctrl=True),
        _ours_base(QWEN36_35B_SPEC, "15_Ours-P3_7nm_320MB_Pinned", density_profile="CoPackaged_7nm_Tier0", weight_pool_mib=320.0, allocation_policy="draft_first", draft_exec_mode="full_pinned_cim", stream_bw_gbps=512.0, use_uq816_ctrl=True),
    ]

    # Iso-capacity checks at physical P1 (18 MiB), P2 (32 MiB), P3 (320 MiB 7nm)
    iso_cfgs: List[Tuple[str, float, str, str, float]] = [
        ("P1-18MB-28nm", 18.0, "EvaCIM_SCR32_28nm", "inplace_3dhb_dram_nmp", 256.0),
        ("P2-32MB-28nm-DB256", 32.0, "EvaCIM_SCR32_28nm", "double_buffer_pipeline_cim", 256.0),
        ("P3-320MB-7nm", 320.0, "CoPackaged_7nm_Tier0", "full_pinned_cim", 512.0),
    ]

    ref_lat = _ours_base(QWEN36_35B_SPEC, "Ref: Ours-P1-Lat")
    ref_t12 = _ours_base(QWEN36_35B_SPEC, "T12: Exact-Top8", tiebreak_eps=0.0)
    ledger_specs: List[Tuple[int, str, str, str, V50SystemConfig, float, V50SystemConfig, str, str]] = [
        (1, "Static-Tree W=12 Topology", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L1: Static-Tree-W12", verify_topology="static_tree"), 0.25, ref_lat, "REJECTED", "Tree W=12 extra branches increase NMP/target conflict cost faster than accepted gains"),
        (2, "Confidence-Gated Pivot-Tree W=12", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L2: Pivot-Tree-W12", verify_topology="pivot_tree"), 0.25, ref_lat, "REJECTED", "Even with PAVA gating, tree branches degrade throughput and EDP under physical NMP contention"),
        (3, "Remove PAVA Isotonic Calibration", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L3: No-PAVA", use_pava_conf=False), 0.25, ref_lat, "KEPT (PAVA Helps)", "Removing PAVA degrades calibration precision and width selection"),
        (4, "Remove Entropy Weighting (alpha=0.0)", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L4: StaticFreq-alpha0"), 0.0, ref_lat, "MARGINAL / KEPT", "Evaluated at entropy_alpha=0.0 on 18 MiB P1 pool"),
        (5, "LRU Dynamic Expert Reload (lru_reload)", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L5: LRU-Reload", pinning_policy="lru_reload"), 0.25, ref_lat, "REJECTED", "Per-round dynamic HBM reload incurs severe bus & CIM-write stall penalty"),
        (6, "Legacy uQ8.8 Accumulator (lr_shift=10)", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L6: uQ8.8-lr10", use_uq816_ctrl=False, rtl_lr_shift=10), 0.25, ref_lat, "FIXED BY v5.0", "uQ8.8 stalls in shift deadzone (lam_q8=103 vs fixed-point 204.8); uQ8.16 removes deadzone"),
        (7, "Host-Sync Software Scheduler (+15% HostSync)", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L7: HostSync-15pct", scheduler_policy="vanilla_prism_sync", tiers=(2, 4, 8, 16), host_sync_penalty_ratio=0.15), 0.25, ref_lat, "REJECTED", "Software host synchronization barrier loses to 12.0 ns 250 MHz on-chip RTL controller"),
        (8, "Host-Side FP64 Ideal Zero-Overhead Upper Bound", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L8: FP64-ZeroOverhead", use_fp64_scheduler=True, ctrl_eval_latency_ns=12.0), 0.25, ref_lat, "PARITY VERIFIED", "24-bit uQ8.16 matches FP64 steady-state throughput within rounding noise"),
        (9, "GDN Off-Chip DRAM Rollback", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L9: GDN-OffchipDRAM", gdn_state_mode="offchip_dram"), 0.25, ref_lat, "REPLACED BY PILLAR C", "30-layer GDN DRAM rollback causes catastrophic throughput collapse (~28-30 tok/s)"),
        (10, "GDN 24 MiB Sequential Replay (No Rank-k)", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L10: GDN-SeqSRAM", gdn_state_mode="seq_sram_24mb"), 0.25, ref_lat, "REPLACED BY PILLAR C", "Sequential per-step state replay costs k-linear RMW passes instead of ceil(k/8)"),
        (11, "GDN Dual-Bank 32.87 MiB (No Draft Overlap)", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L11: GDN-Dual33-Sync", gdn_state_mode="rankk_fp8_dual33mb_sync"), 0.25, ref_lat, "TRADE-OFF", "Eliminates Delta-Log replay when k<=8 at +8.87 MiB 6T SRAM cost & 0% draft overlap"),
        (12, "GDN 24 MiB MXFP6 Rank-k Async", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L12: GDN-MXFP6-Async", gdn_state_mode="rankk_mxfp6_24mb_async"), 0.25, ref_lat, "STORAGE-SAVING (30.72us @ 1024L)", "Compresses state 15.0->11.72 MiB (w/ E8M0) and expands Hybrid KV 6.13->9.41 MiB (963 tok); fixed 1024-lane stays 30.72 us, or 24.00 us with 82-slice 1312-lane widening"),
        (13, "No Probe (Blind Cold Routing)", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L13: Blind-NoProbe", probe_quant="none"), 0.25, ref_lat, "KEPT (PROBE HELPS)", "4L W4A8 probe consumes only 1.0 MiB CIM while trimming wasted cold NMP loads"),
        (14, "Optional TieBreak (eps=0.02, Worst-Case Penalty)", "top12_q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L14: TieBreak-0.02-Pen", tiebreak_eps=0.02, apply_top1_penalty=True, top1_match_ratio=0.98845), 0.25, ref_t12, "OPTIONAL APPROX ONLY", "Reduces bank depth via swap without free lunch; strictly quarantined from primary lossless path"),
        (15, "S1 Stress: 12.5 MiB CIM @ 64 GB/s Serial Stream", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L15: S1-12p5MB-64GBs", weight_pool_mib=12.5, allocation_policy="draft_first", draft_exec_mode="serial_stream_cim", stream_bw_gbps=64.0), 0.25, ref_lat, "FALSIFIED / AVOIDED BY P1", "Streaming 183 MiB unpinned DFlash-6L over 64 GB/s x16 DDR collapses below AR"),
        (16, "512 GB/s Bus vs 256 GB/s DB @ 18 MiB CIM Pool", "q36", "qwen36_dflash_b16", _ours_base(QWEN36_35B_SPEC, "L16: DB-512GBs-18MB", weight_pool_mib=18.0, allocation_policy="draft_first", draft_exec_mode="double_buffer_pipeline_cim", stream_bw_gbps=512.0), 0.25, ref_lat, "WRITE-PORT BOUNDED (204.8 GB/s)", "400 MHz CIM write port (204.8 GB/s) caps double-buffer streaming; P1 NMP-Draft bypasses writes"),
    ]

    warm_jobs: List[Tuple[str, V50SystemConfig, str, float, bool]] = [
        ("q36", c, "qwen36_dflash_b16", 0.25, False) for c in waterfall_cfgs_q36
    ]
    for lbl, cap, prof, emode, bw in iso_cfgs:
        ap = "hybrid_knapsack" if emode == "inplace_3dhb_dram_nmp" else "draft_first"
        warm_jobs.append(("q36", _fair_static_w8(QWEN36_35B_SPEC, f"Static-W8-{lbl}", density_profile=prof, weight_pool_mib=cap, allocation_policy=ap, draft_exec_mode=emode, stream_bw_gbps=bw), "qwen36_dflash_b16", 0.25, False))
        warm_jobs.append(("q36", _ours_base(QWEN36_35B_SPEC, f"Ours-{lbl}", density_profile=prof, weight_pool_mib=cap, allocation_policy=ap, draft_exec_mode=emode, stream_bw_gbps=bw), "qwen36_dflash_b16", 0.25, False))
    warm_jobs.append(("q36", ref_lat, "qwen36_dflash_b16", 0.25, False))
    warm_jobs.append(("top12_q36", ref_t12, "qwen36_dflash_b16", 0.25, False))
    for _, _, st, am, cfg, al, _, _, _ in ledger_specs:
        warm_jobs.append((st, cfg, am, al, False))
    runner.warm(warm_jobs)

    waterfall_q36: List[Dict[str, Any]] = []
    prev_tps = ar_tps = None
    for cfg in waterfall_cfgs_q36:
        r = runner.run("q36", cfg, "qwen36_dflash_b16")
        s = _result_summary(r)
        if ar_tps is None:
            ar_tps = r.throughput_tok_s
        s["speedup_vs_ar"] = round(r.throughput_tok_s / max(1e-9, ar_tps), 4)
        s["step_delta_pct"] = round(100.0 * (r.throughput_tok_s - prev_tps) / prev_tps, 2) if prev_tps else 0.0
        waterfall_q36.append(s)
        prev_tps = r.throughput_tok_s

    iso_rows: List[Dict[str, Any]] = []
    for lbl, cap, prof, emode, bw in iso_cfgs:
        ap = "hybrid_knapsack" if emode == "inplace_3dhb_dram_nmp" else "draft_first"
        r_b = runner.run("q36", _fair_static_w8(QWEN36_35B_SPEC, f"Static-W8-{lbl}", density_profile=prof, weight_pool_mib=cap, allocation_policy=ap, draft_exec_mode=emode, stream_bw_gbps=bw), "qwen36_dflash_b16")
        r_o = runner.run("q36", _ours_base(QWEN36_35B_SPEC, f"Ours-{lbl}", density_profile=prof, weight_pool_mib=cap, allocation_policy=ap, draft_exec_mode=emode, stream_bw_gbps=bw), "qwen36_dflash_b16")
        ci = bootstrap_micro_and_macro_ci(r_o, r_b, "speedup", n_boot=2000)
        iso_rows.append({
            "regime": lbl,
            "weight_pool_mib": cap,
            "density_profile": prof,
            "draft_exec_mode": emode,
            "static_w8": _result_summary(r_b),
            "ours_v50": _result_summary(r_o),
            "speedup_ci": ci,
        })

    # uQ8.8 vs uQ8.16 vs FP64 Fixed-Point Dual Accumulator Stress Test
    uq88 = RAPRISMv5HardwareController(lambda_init_q8=103, lr_shift=10, use_uq816=False)
    uq816 = RAPRISMv5HardwareController(lambda_init_q8=103, lr_shift=10, use_uq816=True)
    lam_q8_fp64 = 103.0
    traj_u88, traj_u816, traj_fp64 = [], [], []
    for step in range(400):
        uq88.step(eval_valid=False, pinned_mask=0, req_masks=[0] * 8, exp_accept_q8s=[0] * 8, base_costs=[0] * 8, cost_per_hot=0, cost_per_cold=0, cost_per_conflict=0, commit_valid=True, actual_accepted=8, actual_cost_units=10)
        uq816.step(eval_valid=False, pinned_mask=0, req_masks=[0] * 8, exp_accept_q8s=[0] * 8, base_costs=[0] * 8, cost_per_hot=0, cost_per_cold=0, cost_per_conflict=0, commit_valid=True, actual_accepted=8, actual_cost_units=10)
        lam_q8_fp64 = max(1.0, min(65535.0, lam_q8_fp64 + ((256.0 * 8.0 - lam_q8_fp64 * 10.0) / 1024.0)))
        if step in (0, 9, 49, 99, 199, 299, 399):
            traj_u88.append({"step": step + 1, "lambda_q8": uq88.lambda_q8})
            traj_u816.append({"step": step + 1, "lambda_q8": uq816.lambda_q8})
            traj_fp64.append({"step": step + 1, "lambda_q8": round(lam_q8_fp64, 2)})

    ledger: List[Dict[str, Any]] = []
    for idx, name, st, am, cfg, al, base_cfg, verdict, note in ledger_specs:
        r = runner.run(st, cfg, am, entropy_alpha=al)
        base_r = runner.run(st, base_cfg, am, entropy_alpha=0.25)
        ci = bootstrap_micro_and_macro_ci(r, base_r, "speedup", n_boot=1000)
        edp_ci = bootstrap_micro_and_macro_ci(r, base_r, "edp_ratio", n_boot=1000)
        ledger.append({
            "id": idx, "name": name, "verdict": verdict,
            "tps": round(r.throughput_tok_s, 3), "baseline_tps": round(base_r.throughput_tok_s, 3),
            "speedup_vs_ref": round(ci["micro"]["point"], 4), "speedup_ci95": [round(x, 4) for x in ci["micro"]["ci95"]],
            "edp_speedup_vs_ref": round(edp_ci["micro"]["point"], 4), "energy_per_tok_mj": round(r.energy_per_tok_mj, 5),
            "avg_power_w": round(r.avg_power_w, 4), "mean_accept_len": round(r.mean_accept_len, 4),
            "mean_max_bank_depth": round(r.mean_max_bank_depth, 4), "gdn_mean_passes": round(r.gdn_mean_passes, 4),
            "note": note,
        })

    return _save_json("exp4_unified_ablation_and_falsification.json", {
        "waterfall_16step_q36": waterfall_q36,
        "iso_sram_fair_comparisons": iso_rows,
        "uq816_vs_uq88_deadzone_proof": {
            "load": {"actual_accepted": 8, "actual_cost_units": 10, "lr_shift": 10, "exact_fixed_point_q8": 204.8},
            "uQ8_8_trajectory": traj_u88, "uQ8_16_trajectory": traj_u816, "fp64_trajectory": traj_fp64,
            "uQ8_8_final_q8": uq88.lambda_q8, "uQ8_16_final_q8": uq816.lambda_q8,
        },
        "negative_falsification_ledger_14items": ledger,
        "negative_falsification_ledger_16items": ledger,
    })


def run_exp5(runner: CachedV50Runner) -> Dict[str, Any]:
    print("[Exp 5] Physical DSE: Capacity (8..320 MiB), BW (32..512 GB/s), HostSync, Ctx, NMP...", flush=True)

    caps_physical = (8.0, 12.5, 16.0, 18.0, 32.0, 64.0, 128.0, 192.0, 320.0)
    bws_mode = (32.0, 64.0, 128.0, 256.0, 512.0)
    modes_sweep = ("serial_stream_cim", "double_buffer_pipeline_cim", "hierarchical_prefetch_cim", "inplace_3dhb_dram_nmp")
    caps_summary = (12.5, 18.0, 32.0, 64.0, 128.0, 192.0, 320.0)

    warm_jobs: List[Tuple[str, V50SystemConfig, str, float, bool]] = []
    # Exp I Physical capacity sweep
    for cap in caps_physical:
        warm_jobs.append(("q36", _ours_base(QWEN36_35B_SPEC, f"Cap-DB64-{cap}", weight_pool_mib=cap, allocation_policy="draft_first", draft_exec_mode="full_pinned_cim" if cap >= 196.0 else "double_buffer_pipeline_cim", stream_bw_gbps=64.0), "qwen36_dflash_b16", 0.25, False))
        warm_jobs.append(("q36", _ours_base(QWEN36_35B_SPEC, f"Cap-DB256-{cap}", weight_pool_mib=cap, allocation_policy="draft_first", draft_exec_mode="full_pinned_cim" if cap >= 196.0 else "double_buffer_pipeline_cim", stream_bw_gbps=256.0), "qwen36_dflash_b16", 0.25, False))
        warm_jobs.append(("q36", _ours_base(QWEN36_35B_SPEC, f"Cap-NMP-{cap}", weight_pool_mib=cap, allocation_policy="hybrid_knapsack", draft_exec_mode="full_pinned_cim" if cap >= 196.0 else "inplace_3dhb_dram_nmp", stream_bw_gbps=256.0), "qwen36_dflash_b16", 0.25, False))
    for cap in caps_summary:
        em = "full_pinned_cim" if cap >= 196.0 else "inplace_3dhb_dram_nmp"
        em_q30 = "full_pinned_cim" if cap >= 136.0 else "inplace_3dhb_dram_nmp"
        warm_jobs.append(("q36", _fair_static_w8(QWEN36_35B_SPEC, f"Q36-W8-{cap}", weight_pool_mib=cap, draft_exec_mode=em), "qwen36_dflash_b16", 0.25, False))
        warm_jobs.append(("q30", _ours_base(QWEN3_30B_A3B_SPEC, f"Q30-Ours-{cap}", weight_pool_mib=cap, draft_exec_mode=em_q30), "qwen3_30b_dflash_b16", 0.25, False))
        warm_jobs.append(("q30", _fair_static_w8(QWEN3_30B_A3B_SPEC, f"Q30-W8-{cap}", weight_pool_mib=cap, draft_exec_mode=em_q30), "qwen3_30b_dflash_b16", 0.25, False))

    # Exp II Bandwidth x loading mode sweep @ 18 MiB
    for bw in bws_mode:
        for em in modes_sweep:
            ap = "hybrid_knapsack" if em == "inplace_3dhb_dram_nmp" else "draft_first"
            warm_jobs.append(("q36", _ours_base(QWEN36_35B_SPEC, f"BW{bw}-{em}", weight_pool_mib=18.0, allocation_policy=ap, draft_exec_mode=em, stream_bw_gbps=bw), "qwen36_dflash_b16", 0.25, False))

    # Host sync, context length, NMP channels
    warm_jobs.append(("q36", _ours_base(QWEN36_35B_SPEC, "OnChip-RTL-250MHz"), "qwen36_dflash_b16", 0.25, False))
    for pen in (0.0, 0.08, 0.15, 0.25, 0.40):
        warm_jobs.append(("q36", _ours_base(QWEN36_35B_SPEC, f"HostSync-{int(pen*100)}pct", scheduler_policy="vanilla_prism_sync", host_sync_penalty_ratio=pen), "qwen36_dflash_b16", 0.25, False))
    for ctx in (1024, 4096, 16384, 32768, 65536):
        warm_jobs.append(("q36", _ours_base(QWEN36_35B_SPEC, f"Ctx{ctx}-DRAM", gdn_state_mode="offchip_dram", context_len=ctx), "qwen36_dflash_b16", 0.25, False))
        warm_jobs.append(("q36", _ours_base(QWEN36_35B_SPEC, f"Ctx{ctx}-FP8", gdn_state_mode="rankk_fp8_24mb_async", context_len=ctx), "qwen36_dflash_b16", 0.25, False))
        warm_jobs.append(("q36", _ours_base(QWEN36_35B_SPEC, f"Ctx{ctx}-MXFP6", gdn_state_mode="rankk_mxfp6_24mb_async", context_len=ctx), "qwen36_dflash_b16", 0.25, False))
    for nch in (8, 16, 24):
        for bw in (12.0, 16.0, 24.0):
            warm_jobs.append(("q36", _ours_base(QWEN36_35B_SPEC, f"NMP{nch}-BW{int(bw)}", nmp_channels=nch, hb_bw_per_channel_gbps=bw), "qwen36_dflash_b16", 0.25, False))
    runner.warm(warm_jobs)

    phys_cap_rows: List[Dict[str, Any]] = []
    for cap in caps_physical:
        r_64 = runner.run("q36", _ours_base(QWEN36_35B_SPEC, f"Cap-DB64-{cap}", weight_pool_mib=cap, allocation_policy="draft_first", draft_exec_mode="full_pinned_cim" if cap >= 196.0 else "double_buffer_pipeline_cim", stream_bw_gbps=64.0), "qwen36_dflash_b16")
        r_256 = runner.run("q36", _ours_base(QWEN36_35B_SPEC, f"Cap-DB256-{cap}", weight_pool_mib=cap, allocation_policy="draft_first", draft_exec_mode="full_pinned_cim" if cap >= 196.0 else "double_buffer_pipeline_cim", stream_bw_gbps=256.0), "qwen36_dflash_b16")
        r_nmp = runner.run("q36", _ours_base(QWEN36_35B_SPEC, f"Cap-NMP-{cap}", weight_pool_mib=cap, allocation_policy="hybrid_knapsack", draft_exec_mode="full_pinned_cim" if cap >= 196.0 else "inplace_3dhb_dram_nmp", stream_bw_gbps=256.0), "qwen36_dflash_b16")
        phys_cap_rows.append({
            "weight_pool_mib": cap,
            "db_64gbs_tps": round(r_64.throughput_tok_s, 3), "db_64gbs_e_mj": round(r_64.energy_per_tok_mj, 4), "db_64gbs_wait_ms": round(r_64.exposed_stream_wait_ms, 2),
            "db_256gbs_tps": round(r_256.throughput_tok_s, 3), "db_256gbs_e_mj": round(r_256.energy_per_tok_mj, 4), "db_256gbs_wait_ms": round(r_256.exposed_stream_wait_ms, 2),
            "nmp_draft_tps": round(r_nmp.throughput_tok_s, 3), "nmp_draft_e_mj": round(r_nmp.energy_per_tok_mj, 4), "nmp_draft_tok_per_j": round(r_nmp.tok_per_j, 2),
            "nmp_draft_power_w": round(r_nmp.avg_power_w, 3), "nmp_hot_pinned_mib": round(r_nmp.hot_pinned_mib, 2), "nmp_draft_pinned_mib": round(r_nmp.draft_pinned_mib, 2),
            "area_evacim_scr32_mm2": compute_physical_area_and_static_power("EvaCIM_SCR32_28nm", cap, 1.0, 24.0, True)["total_area_mm2"],
            "area_isscc26_raw_mm2": compute_physical_area_and_static_power("ISSCC26_RawTile_28nm", cap, 1.0, 24.0, True)["total_area_mm2"],
            "area_7nm_mm2": compute_physical_area_and_static_power("CoPackaged_7nm_Tier0", cap, 1.0, 24.0, True)["total_area_mm2"],
        })

    bw_rows: List[Dict[str, Any]] = []
    for bw in bws_mode:
        row: Dict[str, Any] = {"stream_bw_gbps": bw}
        for em in modes_sweep:
            ap = "hybrid_knapsack" if em == "inplace_3dhb_dram_nmp" else "draft_first"
            r_m = runner.run("q36", _ours_base(QWEN36_35B_SPEC, f"BW{bw}-{em}", weight_pool_mib=18.0, allocation_policy=ap, draft_exec_mode=em, stream_bw_gbps=bw), "qwen36_dflash_b16")
            short = {"serial_stream_cim": "serial", "double_buffer_pipeline_cim": "double_buffer", "hierarchical_prefetch_cim": "prefetch", "inplace_3dhb_dram_nmp": "nmp_draft"}[em]
            row[f"{short}_tps"] = round(r_m.throughput_tok_s, 3)
            row[f"{short}_e_mj"] = round(r_m.energy_per_tok_mj, 4)
            row[f"{short}_power_w"] = round(r_m.avg_power_w, 3)
            row[f"{short}_wait_ms"] = round(r_m.exposed_stream_wait_ms, 2)
        bw_rows.append(row)

    sram_sweep: List[Dict[str, Any]] = []
    for cap in caps_summary:
        em = "full_pinned_cim" if cap >= 196.0 else "inplace_3dhb_dram_nmp"
        em_q30 = "full_pinned_cim" if cap >= 136.0 else "inplace_3dhb_dram_nmp"
        r_q36_o = runner.run("q36", _ours_base(QWEN36_35B_SPEC, f"Cap-NMP-{cap}", weight_pool_mib=cap, allocation_policy="hybrid_knapsack", draft_exec_mode=em, stream_bw_gbps=256.0), "qwen36_dflash_b16")
        r_q36_s = runner.run("q36", _fair_static_w8(QWEN36_35B_SPEC, f"Q36-W8-{cap}", weight_pool_mib=cap, draft_exec_mode=em), "qwen36_dflash_b16")
        r_q30_o = runner.run("q30", _ours_base(QWEN3_30B_A3B_SPEC, f"Q30-Ours-{cap}", weight_pool_mib=cap, draft_exec_mode=em_q30), "qwen3_30b_dflash_b16")
        r_q30_s = runner.run("q30", _fair_static_w8(QWEN3_30B_A3B_SPEC, f"Q30-W8-{cap}", weight_pool_mib=cap, draft_exec_mode=em_q30), "qwen3_30b_dflash_b16")
        sram_sweep.append({
            "weight_pool_mib": cap,
            "hot_sram_mb": cap,
            "q36_ours_tps": round(r_q36_o.throughput_tok_s, 3), "q36_ours_e_mj": round(r_q36_o.energy_per_tok_mj, 5), "q36_ours_hit": round(r_q36_o.hot_hit_rate, 4), "q36_static_w8_tps": round(r_q36_s.throughput_tok_s, 3),
            "q30_ours_tps": round(r_q30_o.throughput_tok_s, 3), "q30_ours_e_mj": round(r_q30_o.energy_per_tok_mj, 5), "q30_ours_hit": round(r_q30_o.hot_hit_rate, 4), "q30_static_w8_tps": round(r_q30_s.throughput_tok_s, 3),
        })

    r_rtl = runner.run("q36", _ours_base(QWEN36_35B_SPEC, "OnChip-RTL-250MHz"), "qwen36_dflash_b16")
    host_sync_rows = []
    for pen in (0.0, 0.08, 0.15, 0.25, 0.40):
        r_hs = runner.run("q36", _ours_base(QWEN36_35B_SPEC, f"HostSync-{int(pen*100)}pct", scheduler_policy="vanilla_prism_sync", host_sync_penalty_ratio=pen), "qwen36_dflash_b16")
        host_sync_rows.append({"penalty_ratio": pen, "tps": round(r_hs.throughput_tok_s, 3), "energy_per_tok_mj": round(r_hs.energy_per_tok_mj, 5), "speedup_of_onchip_rtl": round(r_rtl.throughput_tok_s / max(1e-9, r_hs.throughput_tok_s), 4)})

    ctx_rows = []
    for ctx in (1024, 4096, 16384, 32768, 65536):
        r_d = runner.run("q36", _ours_base(QWEN36_35B_SPEC, f"Ctx{ctx}-DRAM", gdn_state_mode="offchip_dram", context_len=ctx), "qwen36_dflash_b16")
        r_f = runner.run("q36", _ours_base(QWEN36_35B_SPEC, f"Ctx{ctx}-FP8", gdn_state_mode="rankk_fp8_24mb_async", context_len=ctx), "qwen36_dflash_b16")
        r_m = runner.run("q36", _ours_base(QWEN36_35B_SPEC, f"Ctx{ctx}-MXFP6", gdn_state_mode="rankk_mxfp6_24mb_async", context_len=ctx), "qwen36_dflash_b16")
        ctx_rows.append({"context_len": ctx, "offchip_dram_tps": round(r_d.throughput_tok_s, 3), "fp8_rankk_24mb_tps": round(r_f.throughput_tok_s, 3), "mxfp6_rankk_24mb_tps": round(r_m.throughput_tok_s, 3), "fp8_e_mj": round(r_f.energy_per_tok_mj, 5), "mxfp6_e_mj": round(r_m.energy_per_tok_mj, 5)})

    nmp_dse = []
    for nch in (8, 16, 24):
        for bw in (12.0, 16.0, 24.0):
            r_n = runner.run("q36", _ours_base(QWEN36_35B_SPEC, f"NMP{nch}-BW{int(bw)}", nmp_channels=nch, hb_bw_per_channel_gbps=bw), "qwen36_dflash_b16")
            nmp_dse.append({"nmp_channels": nch, "hb_bw_per_ch_gbps": bw, "aggregate_nmp_bw_gbps": round(nch * bw, 1), "tps": round(r_n.throughput_tok_s, 3), "energy_per_tok_mj": round(r_n.energy_per_tok_mj, 5), "avg_power_w": round(r_n.avg_power_w, 3)})

    nmp_ev = runner.sims["q36"]._get_nmp_eval(16, 4, 16.0)
    crossover = []
    for label, spec in [
        ("Qwen3.6-256E (w4=1.5MB)", QWEN36_35B_SPEC),
        ("Qwen3-30B-128E (w4=2.25MB)", QWEN3_30B_A3B_SPEC),
        ("FineMoE-64E (w4=2.25MB)", FINE_64E_SPEC),
        ("Mixtral-8x7B-8E (w4=84MB)", MIXTRAL_8X7B_SPEC),
    ]:
        rows_w = []
        for w in (1, 2, 4, 8, 12, 16):
            l_nmp, e_nmp = nmp_ev.single_bank_expert_cost(w, spec)
            l_rel, e_rel = nmp_ev.single_streamed_logic_expert_cost(w, spec)
            rows_w.append({"w": w, "nmp_lat_ns": round(l_nmp, 2), "nmp_en_uj": round(e_nmp / 1e6, 3), "reload_lat_ns": round(l_rel, 2), "reload_en_uj": round(e_rel / 1e6, 3), "nmp_faster": bool(l_nmp < l_rel)})
        crossover.append({"model": label, "expert_w4_mb": spec.expert_w4_mb, "per_w": rows_w})

    return _save_json("exp5_hardware_dse_and_granularity.json", {
        "physical_capacity_sweep": phys_cap_rows,
        "bandwidth_loading_mode_sweep": bw_rows,
        "sram_capacity_sweep": sram_sweep,
        "host_sync_penalty_sweep": host_sync_rows,
        "context_length_scaling": ctx_rows,
        "nmp_channel_bw_sweep": nmp_dse,
        "nmp_vs_reload_crossover": crossover,
    })


def run_exp6(runner: CachedV50Runner, yosys_v50: Dict[str, Any]) -> Dict[str, Any]:
    print("[Exp 6] Density recalibration, physical area (no GDN double-count), power & EE breakdown...", flush=True)
    cfgs_q36 = {
        "ar_base": V50SystemConfig(name="AR (Base)", draft_paradigm="none", max_draft_w=1, pinning_policy="none", bank_policy="modulo_default", use_dual_mode_gdn_sram=False, scheduler_policy="ar", tiers=TIERS_8WAY, weight_pool_mib=0.0, include_static_power=True, use_uq816_ctrl=False),
        "ar_fair": _ar_fair_samehw(QWEN36_35B_SPEC, "AR-Fair-SameHW"),
        "static_w16": _fair_static_w8(QWEN36_35B_SPEC, "Static-W16", static_width=16),
        "s1_stress": _ours_base(QWEN36_35B_SPEC, "S1-Stress-12p5MB-64GBs", weight_pool_mib=12.5, allocation_policy="draft_first", draft_exec_mode="serial_stream_cim", stream_bw_gbps=64.0),
        "ours_lat_p1": _ours_base(QWEN36_35B_SPEC, "Ours-v5.0-P1-Lat (18MB)"),
        "ours_mxfp6_p1": _ours_base(QWEN36_35B_SPEC, "Ours-v5.0-P1-MXFP6-Lat", gdn_state_mode="rankk_mxfp6_24mb_async"),
        "ours_edp_p1": _ours_base(QWEN36_35B_SPEC, "Ours-v5.0-P1-EDP", scheduler_policy="ra_prism_edp"),
        "ours_energy_p1": _ours_base(QWEN36_35B_SPEC, "Ours-v5.0-P1-Energy", scheduler_policy="ra_prism_energy", spill=0),
        "ours_frugal_32mb": _ours_base(QWEN36_35B_SPEC, "Ours-v5.0-Frugal32", weight_pool_mib=32.0, allocation_policy="hybrid_knapsack", draft_exec_mode="inplace_3dhb_dram_nmp"),
        "ours_p2_32mb_db256": _ours_base(QWEN36_35B_SPEC, "Ours-v5.0-P2-32MB-DB256", weight_pool_mib=32.0, allocation_policy="draft_first", draft_exec_mode="double_buffer_pipeline_cim", stream_bw_gbps=256.0),
        "ours_p3_7nm_320mb": _ours_base(QWEN36_35B_SPEC, "Ours-v5.0-P3-7nm-320MB", density_profile="CoPackaged_7nm_Tier0", weight_pool_mib=320.0, allocation_policy="draft_first", draft_exec_mode="full_pinned_cim", stream_bw_gbps=512.0),
    }
    runner.warm([("q36", c, "qwen36_dflash_b16", 0.25, False) for c in cfgs_q36.values()])
    res = {k: runner.run("q36", c, "qwen36_dflash_b16") for k, c in cfgs_q36.items()}

    sched_logic_mm2 = float(yosys_v50["ra_prism_v5_ctrl"]["projected_28nm_area_mm2"])

    def _area_profile(profile_name: str, weight_mib: float, state_mb: float, has_gdn: bool, probe_mib: float = 1.0) -> Dict[str, Any]:
        ap = compute_physical_area_and_static_power(profile_name, pinned_weight_mib=weight_mib, probe_mib=probe_mib, state_sram_mib=state_mb, has_gdn=has_gdn)
        tot = float(ap["total_area_mm2"])
        gdn_mm2 = float(ap["gdn_engine_mm2"])
        ctrl_mm2 = float(ap["ctrl_rtl_mm2"])
        return {
            **ap,
            "pinned_weight_mib": round(weight_mib, 2),
            "state_sram_mib": round(state_mb, 4),
            "sched_rtl_v5_mm2": round(ctrl_mm2, 4),
            "gdn_1024lane_rtl_v5_mm2": round(gdn_mm2, 4),
            "total_v50_logic_die_mm2": tot,
            "sched_pct_of_die": round(100.0 * ctrl_mm2 / max(1e-9, tot), 5),
            "dual_rtl_pct_of_die": round(100.0 * (ctrl_mm2 + gdn_mm2) / max(1e-9, tot), 4),
        }

    density_recal = []
    for pname, prof in DENSITY_PROFILES.items():
        budget_pool = max_weight_pool_for_area_budget(pname, target_die_mm2=331.02, state_sram_mib=24.0, probe_mib=1.0, has_gdn=True)
        area_320 = compute_physical_area_and_static_power(pname, pinned_weight_mib=320.0, probe_mib=1.0, state_sram_mib=24.0, has_gdn=True)["total_area_mm2"]
        area_18 = compute_physical_area_and_static_power(pname, pinned_weight_mib=18.0, probe_mib=1.0, state_sram_mib=24.0, has_gdn=True)["total_area_mm2"]
        density_recal.append({
            "profile_name": pname,
            "process_nm": prof.process_nm,
            "cim_mm2_per_mib": prof.cim_mm2_per_mib,
            "sram6t_mm2_per_mib": prof.sram6t_mm2_per_mib,
            "global_overhead_frac": prof.global_overhead_frac,
            "f_ctrl_mhz": prof.f_ctrl_mhz,
            "f_cim_mhz": prof.f_cim_mhz,
            "area_320mib_mm2": area_320,
            "area_18mib_mm2": area_18,
            "max_weight_pool_in_331mm2_mib": round(budget_pool, 2),
            "is_legacy_reference": prof.is_legacy_reference,
            "citation": prof.source_citation,
        })

    def _eff_tops_w(r: V50SimulationResult) -> float:
        return round((14.0 * 1e9 / 1e12) / (r.energy_per_tok_mj * 1e-3), 3)

    macro_evals: List[Dict[str, Any]] = []
    q36_sim = runner.sims["q36"]
    for mk in ("FPCIM@ISSCC23", "TP-DCIM@ICCAD24", "MXFP-CIM@ISSCC26"):
        ev = q36_sim._get_cim_eval(mk, 16.0, 16)
        pr = ev.eval_proj(8, 2048, 512)
        macro_evals.append({
            "macro_key": mk, "freq_mhz": pr.freq_mhz,
            "pinned_latency_ns": round(pr.pinned_latency_ns, 2),
            "pinned_energy_uj": round((pr.pinned_l1_energy_pj + pr.pinned_l2_energy_pj) / 1e6, 3),
            "reload_extra_cycles": round(pr.reload_extra_cycles, 1),
            "cluster_area_mm2": round(pr.cluster_area_um2 / 1e6, 4),
        })

    r_lat = res["ours_lat_p1"]
    r_mx = res["ours_mxfp6_p1"]
    r_edp = res["ours_edp_p1"]
    r_en = res["ours_energy_p1"]
    r_frug = res["ours_frugal_32mb"]
    r_b4b = res["static_w16"]

    power_table = [
        {
            "key": k,
            "config_name": r.config_name,
            "throughput_tok_s": round(r.throughput_tok_s, 3),
            "energy_per_tok_mj": round(r.energy_per_tok_mj, 4),
            "dynamic_energy_mj_tok": round(r.dynamic_energy_mj_tok, 4),
            "tok_per_j": round(r.tok_per_j, 3),
            "avg_power_w": round(r.avg_power_w, 4),
            "dynamic_avg_power_w": round(r.dynamic_avg_power_w, 4),
            "pkg_static_power_w": round(r.pkg_static_power_w, 5),
            "static_share_pct": round(100.0 * r.pkg_static_power_w / max(1e-9, r.avg_power_w), 2),
            "area_mm2": round(r.area_mm2, 3),
            "eff_tops_w": _eff_tops_w(r),
        }
        for k, r in res.items()
    ]

    return _save_json("exp6_macro_ee_and_area_breakdown.json", {
        "density_recalibration_table": density_recal,
        "area_profiles_physical": {
            "p1_q36_18mb_28nm": _area_profile("EvaCIM_SCR32_28nm", 18.0, 24.0, True),
            "p1_q30_18mb_28nm_pureattn": _area_profile("EvaCIM_SCR32_28nm", 18.0, 24.0, False),
            "p1_clover_18mb_28nm_self": _area_profile("EvaCIM_SCR32_28nm", 18.0, 24.0, True, probe_mib=0.0),
            "s1_q36_12p5mb_28nm": _area_profile("EvaCIM_SCR32_28nm", 12.5, 24.0, True),
            "p2_q36_32mb_28nm": _area_profile("EvaCIM_SCR32_28nm", 32.0, 24.0, True),
            "p2_scr64_q36_64mb_28nm": _area_profile("EvaCIM_SCR64_28nm", 64.0, 24.0, True),
            "p3_q36_320mb_7nm": _area_profile("CoPackaged_7nm_Tier0", 320.0, 24.0, True),
            "isscc26_raw_12p5mb_28nm": _area_profile("ISSCC26_RawTile_28nm", 12.5, 24.0, True),
            "legacy_320mb_ref": _area_profile("Legacy_Optimistic_28nm", 320.0, 24.0, True),
        },
        "power_and_energy_table_q36": power_table,
        "macro_eval_2048x512_m8": macro_evals,
        "macro_peak_ee_tops_w": 127.54,
        "system_effective_ee_tops_w": {
            "static_w16": _eff_tops_w(r_b4b),
            "ours_lat_18mb": _eff_tops_w(r_lat),
            "ours_mxfp6_18mb": _eff_tops_w(r_mx),
            "ours_frugal_32mb": _eff_tops_w(r_frug),
            "ours_edp_18mb": _eff_tops_w(r_edp),
            "ours_energy_18mb": _eff_tops_w(r_en),
            "ours_p2_32mb_db256": _eff_tops_w(res["ours_p2_32mb_db256"]),
            "ours_p3_7nm_320mb": _eff_tops_w(res["ours_p3_7nm_320mb"]),
        },
        "area_efficiency_tps_per_mm2": {
            "static_w16": round(r_b4b.area_efficiency_tps_per_mm2, 4),
            "ours_lat_18mb": round(r_lat.area_efficiency_tps_per_mm2, 4),
            "ours_mxfp6_18mb": round(r_mx.area_efficiency_tps_per_mm2, 4),
            "ours_frugal_32mb": round(r_frug.area_efficiency_tps_per_mm2, 4),
            "ours_p2_32mb_db256": round(res["ours_p2_32mb_db256"].area_efficiency_tps_per_mm2, 4),
            "ours_p3_7nm_320mb": round(res["ours_p3_7nm_320mb"].area_efficiency_tps_per_mm2, 4),
        },
        "ctrl_energy_pct_of_system": round(100.0 * r_lat.energy_breakdown_mj["controller"] / max(1e-12, r_lat.total_energy_mj), 6),
        "energy_breakdowns_mj": {k: _round_dict(v.energy_breakdown_mj, 5) for k, v in res.items()},
        "width_histograms_q36": {
            "ours_lat_overall": r_lat.selected_widths_hist,
            "ours_edp_overall": r_edp.selected_widths_hist,
            "ours_energy_overall": r_en.selected_widths_hist,
            "ours_lat_per_workload": r_lat.per_workload_width_hist,
            "ours_edp_per_workload": r_edp.per_workload_width_hist,
            "ours_energy_per_workload": r_en.per_workload_width_hist,
        },
    })


def run_exp7(runner: CachedV50Runner, live_exp_b: Dict[str, Any]) -> Dict[str, Any]:
    print("[Exp 7] Quarantined Pillar B optional TieBreak Pareto + live BF16 GPU audit under P1...", flush=True)
    results: Dict[str, Any] = {"live_bf16_forward_hook_audit": live_exp_b, "trace_tiebreak_sweeps": {}}
    live_q36_top1 = float(live_exp_b["qwen36_35b"]["arms"]["BankTieBreak_Balanced_e0025"]["top1_greedy_match_pct"]) / 100.0
    live_q30_top1 = float(live_exp_b["qwen3_30b_a3b"]["arms"]["BankTieBreak_Balanced_e0025"]["top1_greedy_match_pct"]) / 100.0

    jobs: List[Tuple[str, V50SystemConfig, str, float, bool]] = []
    meta = []
    for sim_tag, spec, amode, top1_r in [
        ("top12_q36", QWEN36_35B_SPEC, "qwen36_dflash_b16", live_q36_top1),
        ("top12_q30", QWEN3_30B_A3B_SPEC, "qwen3_30b_dflash_b16", live_q30_top1),
    ]:
        c_ex = _ours_base(spec, f"{sim_tag}:Exact_Top8", tiebreak_eps=0.0)
        jobs.append((sim_tag, c_ex, amode, 0.25, False))
        eps_cfgs = []
        for eps in (0.005, 0.01, 0.02, 0.03, 0.05):
            c_opt = _ours_base(spec, f"{sim_tag}:TB-eps{eps}-Opt", tiebreak_eps=eps, apply_top1_penalty=False)
            c_pen = _ours_base(spec, f"{sim_tag}:TB-eps{eps}-Pen", tiebreak_eps=eps, apply_top1_penalty=True, top1_match_ratio=top1_r)
            jobs.append((sim_tag, c_opt, amode, 0.25, False))
            jobs.append((sim_tag, c_pen, amode, 0.25, False))
            eps_cfgs.append((eps, c_opt, c_pen))
        meta.append((sim_tag, amode, top1_r, c_ex, eps_cfgs))
    runner.warm(jobs)

    for sim_tag, amode, top1_r, c_ex, eps_cfgs in meta:
        r_ex = runner.run(sim_tag, c_ex, amode)
        rows = [{**_result_summary(r_ex), "penalty_mode": "exact_lossless", "speedup_vs_exact": 1.0}]
        for eps, c_opt, c_pen in eps_cfgs:
            r_opt = runner.run(sim_tag, c_opt, amode)
            r_pen = runner.run(sim_tag, c_pen, amode)
            ci_opt = bootstrap_micro_and_macro_ci(r_opt, r_ex, "speedup", n_boot=1000)
            ci_pen = bootstrap_micro_and_macro_ci(r_pen, r_ex, "speedup", n_boot=1000)
            rows.append({**_result_summary(r_opt), "penalty_mode": "optimistic_no_accept_loss", "speedup_vs_exact": round(ci_opt["micro"]["point"], 4), "speedup_ci95": [round(x, 4) for x in ci_opt["micro"]["ci95"]]})
            rows.append({**_result_summary(r_pen), "penalty_mode": f"worst_case_top1_penalty_{top1_r:.5f}", "speedup_vs_exact": round(ci_pen["micro"]["point"], 4), "speedup_ci95": [round(x, 4) for x in ci_pen["micro"]["ci95"]]})
        results["trace_tiebreak_sweeps"][sim_tag] = rows

    return _save_json("exp7_pillar_b_live_model_pareto.json", results)


def run_exp8(yosys_v50: Dict[str, Any]) -> Dict[str, Any]:
    print("[Exp 8] Dual-RTL synthesis ledger & closed Rank-k Q7 replay error sweep...", flush=True)
    from resispec_sim.v50_unified_sim import GDNRankKCommitV5Hardware
    hw = GDNRankKCommitV5Hardware()
    rng = np.random.default_rng(777)
    q7_rows: List[Dict[str, Any]] = []
    for k in range(1, 17):
        max_lsb = 0
        abs_errs: List[float] = []
        for _ in range(100):
            s0 = rng.uniform(-0.4, 0.4, size=16)
            alphas = rng.uniform(0.85, 0.99, size=k)
            u_logs = rng.uniform(-0.25, 0.25, size=k)
            k_vecs = rng.uniform(-0.3, 0.3, size=(k, 16))
            s_ref = s0.copy()
            for t in range(k):
                s_ref = alphas[t] * s_ref + u_logs[t] * k_vecs[t]
            s0_q7 = np.clip(np.round(s0 * 128.0), -128, 127).astype(int).tolist()
            a_q7 = np.clip(np.round(alphas * 128.0), 0, 127).astype(int).tolist()
            u_q7 = np.clip(np.round(u_logs * 128.0), -128, 127).astype(int).tolist()
            k_q7 = [[[int(v) for v in np.clip(np.round(k_vecs[t] * 128.0), -128, 127)]] for t in range(k)]
            bank0 = [list(s0_q7)]
            hw.commit(w_ver=16, k_acc=k, alpha_log_q7=a_q7, u_log_q7=u_q7, k_vecs_q7=k_q7, state_bank0_q7=bank0)
            s_ref_q7 = np.clip(np.round(s_ref * 128.0), -128, 127).astype(np.int64)
            diff = np.abs(np.array(bank0[0], dtype=np.int64) - s_ref_q7)
            max_lsb = max(max_lsb, int(diff.max()))
            abs_errs.append(float(diff.mean()))
        q7_rows.append({"k_acc": k, "passes": (k + 7) // 8, "max_q7_lsb_err": max_lsb, "mean_q7_lsb_err": round(float(np.mean(abs_errs)), 4)})
    return _save_json("exp8_rtl_verification_and_sensitivity.json", {"yosys_dual_rtl_synth": yosys_v50, "multipass_q7_error_sweep_k1_16": q7_rows})


def main() -> None:
    t0 = time.time()
    resume_mode = "--resume" in sys.argv
    consolidated = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    yosys_v50 = load_yosys_v50_params()
    probe_summary = json.loads(PROBE_SUMMARY_JSON.read_text(encoding="utf-8"))
    live_exp_b = json.loads(EXP_B_LIVE_JSON.read_text(encoding="utf-8"))

    runner = CachedV50Runner(consolidated)

    def _run_or_load(fname: str, fn: Any, *fargs: Any) -> Dict[str, Any]:
        p = RESULTS_DIR / fname
        if resume_mode and p.exists():
            print(f"[Resume] Loaded existing {fname}", flush=True)
            return json.loads(p.read_text(encoding="utf-8"))
        return fn(*fargs)

    e1 = _run_or_load("exp1_draft_paradigm_and_gdn_physics.json", run_exp1, runner, yosys_v50, probe_summary)
    e2 = _run_or_load("exp2_moe_locality_and_w4a8_probes.json", run_exp2, runner, probe_summary)
    e3 = _run_or_load("exp3_main_e2e_unified_3models.json", run_exp3, runner)
    e4 = _run_or_load("exp4_unified_ablation_and_falsification.json", run_exp4, runner)
    e5 = _run_or_load("exp5_hardware_dse_and_granularity.json", run_exp5, runner)
    e6 = _run_or_load("exp6_macro_ee_and_area_breakdown.json", run_exp6, runner, yosys_v50)
    e7 = _run_or_load("exp7_pillar_b_live_model_pareto.json", run_exp7, runner, live_exp_b)
    e8 = run_exp8(yosys_v50)

    e9 = _save_json("exp9_evidence_audit_summary.json", {
        "simulator": "V50UnifiedSimulator (physically recalibrated EvaCIM_SCR32_28nm P1)",
        "elapsed_sec": round(time.time() - t0, 2),
        "cached_unique_evaluations": len(runner._cache),
        "files_generated": [
            "exp1_draft_paradigm_and_gdn_physics.json",
            "exp2_moe_locality_and_w4a8_probes.json",
            "exp3_main_e2e_unified_3models.json",
            "exp4_unified_ablation_and_falsification.json",
            "exp5_hardware_dse_and_granularity.json",
            "exp6_macro_ee_and_area_breakdown.json",
            "exp7_pillar_b_live_model_pareto.json",
            "exp8_rtl_verification_and_sensitivity.json",
        ],
        "headline_lossless_q36_vs_ar": e3["qwen36_35b_a3b"]["paired_bootstrap_cis"]["ours_lat_vs_ar_speedup"]["micro"],
        "headline_lossless_q36_vs_ar_fair": e3["qwen36_35b_a3b"]["paired_bootstrap_cis"]["ours_lat_vs_ar_fair_speedup"]["micro"],
        "headline_lossless_q36_vs_b4pp": e3["qwen36_35b_a3b"]["paired_bootstrap_cis"]["ours_lat_vs_b4pp_speedup"]["micro"],
        "headline_lossless_q36_vs_wstar": e3["qwen36_35b_a3b"]["paired_bootstrap_cis"]["ours_lat_vs_wstar_speedup"]["micro"],
        "headline_lossless_q30_vs_b4pp": e3["qwen3_30b_a3b"]["paired_bootstrap_cis"]["ours_lat_vs_b4pp_speedup"]["micro"],
        "headline_lossless_clover_vs_b4pp": e3["clover_35b_a3b"]["paired_bootstrap_cis"]["ours_lat_vs_b4pp_speedup"]["micro"],
        "uq88_deadzone_final_q8": e4["uq816_vs_uq88_deadzone_proof"]["uQ8_8_final_q8"],
        "uq816_converged_final_q8": e4["uq816_vs_uq88_deadzone_proof"]["uQ8_16_final_q8"],
    })
    print(json.dumps(e9, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

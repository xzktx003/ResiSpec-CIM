#!/usr/bin/env python3
"""Competitive Baselines, Same-Footprint Bank-Conflict Motivation, 2x2 Spatial Cross-Ablation,
GDN Slice-Count Scaling, and Iso-Area CIM-vs-All-NMP Crossover Audit.

Generates results/v50/exp12_competitive_baselines_and_bank_ablation.json directly from
real held-out Qwen3.6-35B-A3B and Qwen3-30B-A3B traces using V50UnifiedSimulator.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from resispec_sim.macro_models import QWEN36_35B_SPEC, QWEN3_30B_A3B_SPEC, ModelArchSpec
from resispec_sim.ra_prism_scheduler import TIERS_8WAY
from resispec_sim.v50_unified_sim import V50SystemConfig, V50SimulationResult, V50UnifiedSimulator

BENCH_JSON = ROOT / "data/consolidated_spec_benchmarks.json"
Q36_TRACE = ROOT / "data/real_coupled_dflash_qwen36_35b.npz"
Q30_TRACE = ROOT / "data/real_coupled_dflash_qwen3_30b.npz"
OUT_PATH = ROOT / "results/v50/exp12_competitive_baselines_and_bank_ablation.json"

_G_SIMS: Dict[str, V50UnifiedSimulator] = {}


def _base_cfg(spec: ModelArchSpec, name: str, **overrides: Any) -> V50SystemConfig:
    dp = "dflash_6l" if spec.num_gdn_layers > 0 else "dflash2"
    gdn_m = "rankk_fp8_24mb_async" if spec.num_gdn_layers > 0 else "offchip_dram"
    params: Dict[str, Any] = dict(
        name=name,
        macro_key="MXFP-CIM@ISSCC26",
        density_profile="EvaCIM_SCR32_28nm",
        use_physical_pool=True,
        weight_pool_mib=18.0,
        allocation_policy="hybrid_knapsack",
        draft_exec_mode="inplace_3dhb_dram_nmp",
        stream_bw_gbps=256.0,
        bus_efficiency=0.85,
        cim_write_bw_gbps=204.8,
        include_static_power=True,
        draft_paradigm=dp,
        max_draft_w=16,
        tiers=TIERS_8WAY,
        pinning_policy="entropy_nonuniform",
        bank_policy="po2_coact_graph_coloring",
        shadow_replication_ratio=0.25,
        spill_budget=2,
        scheduler_policy="ra_prism_lat",
        use_dual_mode_gdn_sram=(spec.num_gdn_layers > 0 or spec.num_attn_layers > 0),
        gdn_state_mode=gdn_m,
        gdn_num_slices=64,
        probe_quant_mode="w4a8",
        probe_recall=0.82,
        use_uq816_ctrl=True,
        tiebreak_eps=0.0,
    )
    params.update(overrides)
    return V50SystemConfig(**params)


def _compact(r: V50SimulationResult) -> Dict[str, Any]:
    return {
        "name": r.config_name,
        "tps": round(r.throughput_tok_s, 3),
        "e_tok_mj": round(r.energy_per_tok_mj, 4),
        "tok_per_j": round(r.tok_per_j, 3),
        "avg_power_w": round(r.avg_power_w, 4),
        "area_mm2": round(r.area_mm2, 3),
        "tps_per_mm2": round(r.area_efficiency_tps_per_mm2, 4),
        "mean_w": round(r.mean_verify_width, 4),
        "mean_al": round(r.mean_accept_len, 4),
        "mean_max_bank_depth": round(r.mean_max_bank_depth, 4),
        "cold_exp_per_layer": round(r.cold_experts_per_layer_round, 4),
        "gdn_mode": r.gdn_mode,
        "gdn_raw_us": round(r.gdn_mean_raw_commit_us, 4),
        "gdn_exposed_us": round(r.gdn_mean_exposed_us, 4),
        "gdn_p50_us": round(r.gdn_exposed_p50_us, 4),
        "gdn_p95_us": round(r.gdn_exposed_p95_us, 4),
        "gdn_p99_us": round(r.gdn_exposed_p99_us, 4),
        "gdn_max_us": round(r.gdn_exposed_max_us, 4),
        "gdn_nonzero_pct": round(r.gdn_exposed_nonzero_pct, 3),
        "per_workload_tps": {k: round(v, 2) for k, v in r.per_workload_tps.items()},
    }


def _eval_worker(job: Tuple[str, str, V50SystemConfig, str]) -> Tuple[str, Dict[str, Any]]:
    job_key, mkey, cfg, amode = job
    res = _G_SIMS[mkey].evaluate_v50(cfg, accept_mode=amode)
    return job_key, _compact(res)


def run_same_footprint_bank_audit(sim: V50UnifiedSimulator, spec: ModelArchSpec) -> Dict[str, Any]:
    """Quantify 16-bank peak queue depth variance at IDENTICAL distinct expert-activation footprint U."""
    cfg_mod = _base_cfg(spec, "mod_audit", bank_policy="modulo_default", shadow_replication_ratio=0.0, spill_budget=0)
    cfg_mit = _base_cfg(spec, "mit_audit", bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2)
    pin_m, bank_mod = sim.get_placement(cfg_mod)
    _, bank_mit = sim.get_placement(cfg_mit)
    not_pin = ~pin_m.pinned_mask

    test_seqs = np.where(~sim.is_calib)[0]
    B = 16
    L = sim.num_layers

    footprints: List[int] = []
    dmax_mod_list: List[int] = []
    dmax_mit_list: List[int] = []
    win_w_list: List[int] = []

    bmap_mod = bank_mod.bank_map
    bmap_mit = bank_mit.bank_map
    has_sh = bank_mit.has_shadow_bank
    smap_mit = bank_mit.shadow_bank_map

    for w in (4, 8, 12, 16):
        for s_idx in test_seqs:
            st = int(sim.seq_start[s_idx])
            ln = int(sim.seq_len[s_idx])
            plen = min(int(sim.prompt_len[s_idx]), max(0, ln - 1))
            for off in range(plen, ln - w, max(8, w)):
                win = sim.top8_ids[st + off : st + off + w]
                for l in range(0, L, 2):
                    eids = np.unique(win[:, l, :].ravel())
                    cold = eids[not_pin[l, eids]]
                    u = int(cold.size)
                    if u < 4:
                        continue
                    bmod = np.bincount(bmap_mod[l, cold], minlength=B)
                    dm_mod = int(bmod.max())

                    single_cold = cold[~has_sh[l, cold]]
                    dual_cold = cold[has_sh[l, cold]]
                    bmit = np.bincount(bmap_mit[l, single_cold], minlength=B).astype(np.int32)
                    for de in dual_cold:
                        b0 = int(bmap_mit[l, de])
                        b1 = int(smap_mit[l, de])
                        if bmit[b0] <= bmit[b1]:
                            bmit[b0] += 1
                        else:
                            bmit[b1] += 1
                    for _ in range(2):
                        hi_b = int(np.argmax(bmit))
                        if bmit[hi_b] > 1:
                            bmit[hi_b] -= 1
                    dm_mit = int(bmit.max())

                    footprints.append(u)
                    dmax_mod_list.append(dm_mod)
                    dmax_mit_list.append(dm_mit)
                    win_w_list.append(w)

    U_arr = np.array(footprints, dtype=np.int32)
    D_mod = np.array(dmax_mod_list, dtype=np.float64)
    D_mit = np.array(dmax_mit_list, dtype=np.float64)
    W_arr = np.array(win_w_list, dtype=np.int32)

    def r2_linear(x: np.ndarray, y: np.ndarray) -> float:
        X = np.column_stack([np.ones_like(x, dtype=np.float64), x.astype(np.float64)])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ beta
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        return 1.0 - ss_res / max(1e-12, ss_tot)

    target_bins = [16, 24, 32, 48, 64, 80]
    by_footprint: List[Dict[str, Any]] = []
    for u_tgt in target_bins:
        m = U_arr == u_tgt
        if int(m.sum()) < 25:
            m = np.abs(U_arr - u_tgt) <= 1
        if int(m.sum()) < 20:
            continue
        dm = D_mod[m]
        di = D_mit[m]
        by_footprint.append({
            "footprint_u": u_tgt,
            "samples": int(m.sum()),
            "ideal_uniform_depth": round(u_tgt / 16.0, 2),
            "modulo_min": int(dm.min()),
            "modulo_p10": round(float(np.percentile(dm, 10)), 2),
            "modulo_median": round(float(np.median(dm)), 2),
            "modulo_mean": round(float(dm.mean()), 3),
            "modulo_p90": round(float(np.percentile(dm, 90)), 2),
            "modulo_p99": round(float(np.percentile(dm, 99)), 2),
            "modulo_max": int(dm.max()),
            "modulo_max_to_min_ratio": round(float(dm.max() / max(1.0, dm.min())), 3),
            "modulo_p99_to_p10_ratio": round(float(np.percentile(dm, 99) / max(1.0, np.percentile(dm, 10))), 3),
            "mitigated_mean": round(float(di.mean()), 3),
            "mitigated_p90": round(float(np.percentile(di, 90)), 2),
            "mitigated_p99": round(float(np.percentile(di, 99)), 2),
            "mitigated_max": int(di.max()),
            "depth_reduction_pct": round(100.0 * (1.0 - float(di.mean()) / max(1e-9, float(dm.mean()))), 2),
            "p99_reduction_pct": round(100.0 * (1.0 - float(np.percentile(di, 99)) / max(1e-9, float(np.percentile(dm, 99)))), 2),
        })

    by_width: Dict[str, Any] = {}
    for w in (4, 8, 12, 16):
        mw = W_arr == w
        if int(mw.sum()) == 0:
            continue
        by_width[f"W{w}"] = {
            "samples": int(mw.sum()),
            "mean_footprint_u": round(float(U_arr[mw].mean()), 2),
            "modulo_mean_dmax": round(float(D_mod[mw].mean()), 3),
            "modulo_p99_dmax": round(float(np.percentile(D_mod[mw], 99)), 2),
            "mitigated_mean_dmax": round(float(D_mit[mw].mean()), 3),
            "mitigated_p99_dmax": round(float(np.percentile(D_mit[mw], 99)), 2),
            "r2_u_predicting_dmod": round(r2_linear(U_arr[mw], D_mod[mw]), 4),
            "r2_u_predicting_dmit": round(r2_linear(U_arr[mw], D_mit[mw]), 4),
        }

    return {
        "model": spec.name,
        "total_layer_window_samples": int(U_arr.size),
        "overall_r2_w_only_on_dmod": round(r2_linear(W_arr, D_mod), 4),
        "overall_r2_footprint_u_on_dmod": round(r2_linear(U_arr, D_mod), 4),
        "overall_r2_footprint_u_on_dmit": round(r2_linear(U_arr, D_mit), 4),
        "by_exact_footprint": by_footprint,
        "by_width": by_width,
    }


def main() -> None:
    t0 = time.time()
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    sim_q36 = V50UnifiedSimulator(arch=QWEN36_35B_SPEC, trace_path=Q36_TRACE, consolidated_benchmarks=bench, dataset_label="Qwen3.6-35B-A3B")
    sim_q30 = V50UnifiedSimulator(arch=QWEN3_30B_A3B_SPEC, trace_path=Q30_TRACE, consolidated_benchmarks=bench, dataset_label="Qwen3-30B-A3B")
    _G_SIMS["qwen36_35b"] = sim_q36
    _G_SIMS["qwen3_30b"] = sim_q30

    print("[1/2] Running Same-Footprint Bank-Conflict Variance Audit & warming placement cache...", flush=True)
    sf_q36 = run_same_footprint_bank_audit(sim_q36, QWEN36_35B_SPEC)
    sf_q30 = run_same_footprint_bank_audit(sim_q30, QWEN3_30B_A3B_SPEC)

    # Pre-warm placement caches before fork so workers never recompute DSATUR graph coloring!
    for sim, spec in [(sim_q36, QWEN36_35B_SPEC), (sim_q30, QWEN3_30B_A3B_SPEC)]:
        for pl_ov in [
            dict(bank_policy="modulo_default", shadow_replication_ratio=0.0, spill_budget=0),
            dict(bank_policy="coact_graph_coloring", shadow_replication_ratio=0.0, spill_budget=0),
            dict(bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2),
        ]:
            sim.get_placement(_base_cfg(spec, "_warm", **pl_ov))
        for ch in (8, 12, 16, 20, 24):
            sim.get_placement(_base_cfg(spec, f"_warm_ch{ch}", nmp_channels=ch))
            sim.get_placement(_base_cfg(spec, f"_warm_ch{ch}_0m", nmp_channels=ch, weight_pool_mib=0.0, probe_in_6t_sram=True))

    jobs: List[Tuple[str, str, V50SystemConfig, str]] = []

    # 2x2 Spatial Cross-Ablation jobs
    for mkey, spec, amode in [
        ("qwen36_35b", QWEN36_35B_SPEC, "qwen36_dflash_b16"),
        ("qwen3_30b", QWEN3_30B_A3B_SPEC, "qwen3_30b_dflash_b16"),
    ]:
        for pl_name, pl_ov in [
            ("modulo_raw", dict(bank_policy="modulo_default", shadow_replication_ratio=0.0, spill_budget=0)),
            ("dsatur_only", dict(bank_policy="coact_graph_coloring", shadow_replication_ratio=0.0, spill_budget=0)),
            ("dsatur_po2_spill2", dict(bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2)),
        ]:
            for sc_name, sc_ov in [
                ("static_w8", dict(scheduler_policy="static", static_width=8)),
                ("fine_prism_ondie_12ns", dict(scheduler_policy="fine_prism", device_ctrl_latency_us=0.0)),
                ("hybridspec_nmp_ondie_12ns", dict(scheduler_policy="hybridspec_nmp", device_ctrl_latency_us=0.0, use_4layer_probe=False, probe_quant_mode="none")),
                ("hybridspec_nmp_ondie_0p5us", dict(scheduler_policy="hybridspec_nmp", device_ctrl_latency_us=0.5, use_4layer_probe=False, probe_quant_mode="none")),
                ("footprint_only_4l", dict(scheduler_policy="footprint_only")),
                ("ra_prism_bank_aware", dict(scheduler_policy="ra_prism_lat")),
            ]:
                cfg = _base_cfg(spec, f"{mkey}_{pl_name}_{sc_name}", **pl_ov, **sc_ov)
                jobs.append((f"spatial::{mkey}::{pl_name}::{sc_name}", mkey, cfg, amode))
            if spec.num_gdn_layers > 0:
                cfg_hs_full = _base_cfg(
                    spec, f"{mkey}_{pl_name}_hybridspec_full_sync_gdn",
                    **pl_ov,
                    scheduler_policy="hybridspec_nmp",
                    device_ctrl_latency_us=0.5,
                    use_4layer_probe=False,
                    probe_quant_mode="none",
                    gdn_state_mode="rankk_fp8_24mb_sync",
                )
                jobs.append((f"spatial::{mkey}::{pl_name}::hybridspec_full_sync_gdn", mkey, cfg_hs_full, amode))

    # GDN Competitive + Slice Scaling + Fast-NMP jobs
    gdn_regimes: List[Tuple[str, Dict[str, Any]]] = [
        ("offchip_dram_sync", dict(use_dual_mode_gdn_sram=False, gdn_state_mode="offchip_dram", gdn_num_slices=64)),
        ("seq_sram_24mb_sync", dict(gdn_state_mode="seq_sram_24mb", gdn_num_slices=64)),
        ("deltalog_periodic_sync", dict(gdn_state_mode="deltalog_periodic_sync", gdn_num_slices=64)),
        ("deltalog_async_64s", dict(gdn_state_mode="deltalog_async", gdn_num_slices=64)),
        ("specla_verify_fused_64s", dict(gdn_state_mode="specla_verify_fused", gdn_num_slices=64)),
        ("hybridspec_rankk_sync_64s", dict(gdn_state_mode="rankk_fp8_24mb_sync", gdn_num_slices=64)),
        ("rankk_fp8_async_16s", dict(gdn_state_mode="rankk_fp8_24mb_async", gdn_num_slices=16)),
        ("rankk_fp8_async_32s", dict(gdn_state_mode="rankk_fp8_24mb_async", gdn_num_slices=32)),
        ("rankk_fp8_async_64s", dict(gdn_state_mode="rankk_fp8_24mb_async", gdn_num_slices=64)),
        ("rankk_mxfp6_async_32s", dict(gdn_state_mode="rankk_mxfp6_24mb_async", gdn_num_slices=32)),
        ("rankk_mxfp6_async_64s", dict(gdn_state_mode="rankk_mxfp6_24mb_async", gdn_num_slices=64)),
    ]
    substrates: List[Tuple[str, Dict[str, Any]]] = [
        ("28nm_16ch_18m_ctx2k", dict(context_len=2048, nmp_channels=16, weight_pool_mib=18.0)),
        ("28nm_16ch_18m_ctx8k", dict(context_len=8192, nmp_channels=16, weight_pool_mib=18.0)),
        ("28nm_24ch_allnmp_ctx2k", dict(context_len=2048, nmp_channels=24, weight_pool_mib=0.0, probe_in_6t_sram=True)),
        ("7nm_320m_500mhz_ctx2k", dict(
            context_len=2048, density_profile="CoPackaged_7nm_Tier0", weight_pool_mib=320.0,
            draft_exec_mode="full_pinned_cim", nmp_channels=16,
        )),
    ]
    for sub_name, sub_ov in substrates:
        for g_name, g_ov in gdn_regimes:
            cfg = _base_cfg(QWEN36_35B_SPEC, f"{sub_name}_{g_name}", **sub_ov, **g_ov)
            jobs.append((f"gdn::{sub_name}::{g_name}", "qwen36_35b", cfg, "qwen36_dflash_b16"))

    # CIM vs All-NMP Crossover jobs
    for ch in (8, 12, 16, 20, 24):
        for ctx in (1024, 2048, 8192):
            c_cim = _base_cfg(QWEN36_35B_SPEC, f"cim18_ch{ch}_ctx{ctx}", nmp_channels=ch, context_len=ctx, weight_pool_mib=18.0)
            c_nmp = _base_cfg(QWEN36_35B_SPEC, f"allnmp_ch{ch}_ctx{ctx}", nmp_channels=ch, context_len=ctx, weight_pool_mib=0.0, probe_in_6t_sram=True)
            jobs.append((f"xover::ch_{ch}::ctx_{ctx}::fc_cim_18m", "qwen36_35b", c_cim, "qwen36_dflash_b16"))
            jobs.append((f"xover::ch_{ch}::ctx_{ctx}::all_nmp_0m", "qwen36_35b", c_nmp, "qwen36_dflash_b16"))

    n_workers = min(24, max(4, (os.cpu_count() or 8) // 2))
    print(f"[2/2] Running {len(jobs)} parallel evaluations across {n_workers} workers...", flush=True)
    ctx_mp = mp.get_context("fork")
    with ctx_mp.Pool(processes=n_workers) as pool:
        results_list = pool.map(_eval_worker, jobs)
    res_map = dict(results_list)

    spatial_matrix: Dict[str, Any] = {}
    gdn_comparison: Dict[str, Any] = {}
    cim_crossover: Dict[str, Any] = {}

    for k, val in res_map.items():
        parts = k.split("::")
        if parts[0] == "spatial":
            _, mkey, pl_name, sc_name = parts
            spatial_matrix.setdefault(mkey, {}).setdefault(pl_name, {})[sc_name] = val
        elif parts[0] == "gdn":
            _, sub_name, g_name = parts
            gdn_comparison.setdefault(sub_name, {})[g_name] = val
        elif parts[0] == "xover":
            _, ch_k, ctx_k, arm = parts
            cim_crossover.setdefault(ch_k, {}).setdefault(ctx_k, {})[arm] = val

    for ch_k, ctx_dict in cim_crossover.items():
        for ctx_k, d in ctx_dict.items():
            rc = d["fc_cim_18m"]
            rn = d["all_nmp_0m"]
            d["cim_tps_gain_pct"] = round(100.0 * (rc["tps"] / max(1e-9, rn["tps"]) - 1.0), 3)
            d["nmp_area_saving_pct"] = round(100.0 * (1.0 - rn["area_mm2"] / max(1e-9, rc["area_mm2"])), 2)
            d["nmp_tps_per_mm2_ratio"] = round(rn["tps_per_mm2"] / max(1e-9, rc["tps_per_mm2"]), 3)

    out = {
        "generated_at_s": round(time.time() - t0, 2),
        "same_footprint_bank_audit": {"qwen36_35b": sf_q36, "qwen3_30b": sf_q30},
        "spatial_2x2_cross_ablation": spatial_matrix,
        "gdn_competitive_and_slice_scaling": gdn_comparison,
        "cim_vs_allnmp_crossover": cim_crossover,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(jobs)} runs) in {out['generated_at_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

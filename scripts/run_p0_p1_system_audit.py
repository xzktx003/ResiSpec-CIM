#!/usr/bin/env python3
"""P0-2/3/4/5/6 and P1-1/2/4/5/6 System, Iso-Area All-NMP, and Sensitivity Audit.

Generates results/v50/exp11_p0_p1_system_and_architectural_audit.json using
calibrated V50UnifiedSimulator, physical area/static power models, Yosys/OpenSTA
signoff outputs, Verilator HIL outputs, and real held-out execution traces.
"""
from __future__ import annotations

import json
import math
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
sys.path.insert(0, str(ROOT / "scripts"))

from resispec_sim.macro_models import (  # noqa: E402
    ModelArchSpec,
    QWEN36_35B_SPEC,
    QWEN3_30B_A3B_SPEC,
)
from resispec_sim.physical_draft_hierarchy import (  # noqa: E402
    DENSITY_PROFILES,
    compute_physical_area_and_static_power,
)
from resispec_sim.ra_prism_scheduler import TIERS_8WAY  # noqa: E402
from resispec_sim.v50_unified_sim import (  # noqa: E402
    V50SystemConfig,
    V50SimulationResult,
    V50UnifiedSimulator,
    eval_v50_gdn_commit,
    load_yosys_v50_params,
)

RESULTS_DIR = ROOT / "results/v50"
HW_DIR = ROOT / "results/v50_hw"
OUT_PATH = RESULTS_DIR / "exp11_p0_p1_system_and_architectural_audit.json"
BENCH_JSON = ROOT / "data/consolidated_spec_benchmarks.json"
Q36_TRACE = ROOT / "data/real_coupled_dflash_qwen36_35b.npz"
Q30_TRACE = ROOT / "data/real_coupled_dflash_qwen3_30b.npz"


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
        probe_quant_mode="w4a8",
        probe_recall=0.82,
        use_uq816_ctrl=True,
        tiebreak_eps=0.0,
    )
    params.update(overrides)
    return V50SystemConfig(**params)


def _solve_iso_area_state_sram(
    target_area_mm2: float,
    profile_name: str,
    pinned_weight_mib: float,
    probe_mib: float,
    has_gdn: bool,
    gdn_sram_port_mode: str,
    probe_in_6t_sram: bool,
    hot_sram_mode: str,
    nmp_channels: int,
    gdn_mm2_ov: Optional[float],
) -> float:
    lo, hi = 24.0, 128.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        a = compute_physical_area_and_static_power(
            profile_name=profile_name,
            pinned_weight_mib=pinned_weight_mib,
            probe_mib=probe_mib,
            state_sram_mib=mid,
            has_gdn=has_gdn,
            gdn_logic_mm2_override=gdn_mm2_ov,
            gdn_sram_port_mode=gdn_sram_port_mode,
            probe_in_6t_sram=probe_in_6t_sram,
            hot_sram_mode=hot_sram_mode,
            nmp_channels=nmp_channels,
        )["total_area_mm2"]
        if a < target_area_mm2:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


def _solve_iso_area_hot_6t_mib(
    target_area_mm2: float,
    profile_name: str,
    probe_mib: float,
    state_sram_mib: float,
    has_gdn: bool,
    gdn_sram_port_mode: str,
    nmp_channels: int,
    gdn_mm2_ov: Optional[float],
) -> float:
    lo, hi = 0.0, 80.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        a = compute_physical_area_and_static_power(
            profile_name=profile_name,
            pinned_weight_mib=mid,
            probe_mib=probe_mib,
            state_sram_mib=state_sram_mib,
            has_gdn=has_gdn,
            gdn_logic_mm2_override=gdn_mm2_ov,
            gdn_sram_port_mode=gdn_sram_port_mode,
            probe_in_6t_sram=True,
            hot_sram_mode="conventional_6t_mac",
            nmp_channels=nmp_channels,
        )["total_area_mm2"]
        if a < target_area_mm2:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


def _compact(r: V50SimulationResult) -> Dict[str, Any]:
    return {
        "config_name": r.config_name,
        "dataset": r.dataset_name,
        "area_mm2": round(r.area_mm2, 4),
        "throughput_tok_s": round(r.throughput_tok_s, 3),
        "area_eff_tps_per_mm2": round(r.area_efficiency_tps_per_mm2, 4),
        "energy_per_tok_mj": round(r.energy_per_tok_mj, 5),
        "tok_per_j": round(r.tok_per_j, 3),
        "avg_power_w": round(r.avg_power_w, 4),
        "logic_static_power_w": round(r.logic_static_power_w, 5),
        "pkg_static_power_w": round(r.pkg_static_power_w, 5),
        "mean_accept_len": round(r.mean_accept_len, 4),
        "mean_verify_width": round(r.mean_verify_width, 4),
        "hot_hit_rate": round(r.hot_hit_rate, 4),
        "draft_pinned_mib": round(r.draft_pinned_mib, 4),
        "hot_pinned_mib": round(r.hot_pinned_mib, 4),
        "gdn_mode": r.gdn_mode,
        "gdn_sram_port_mode": r.gdn_sram_port_mode,
        "gdn_mean_raw_commit_us": round(r.gdn_mean_raw_commit_us, 4),
        "gdn_mean_exposed_us": round(r.gdn_mean_exposed_us, 4),
        "gdn_exposed_p50_us": round(r.gdn_exposed_p50_us, 4),
        "gdn_exposed_p95_us": round(r.gdn_exposed_p95_us, 4),
        "gdn_exposed_p99_us": round(r.gdn_exposed_p99_us, 4),
        "gdn_exposed_max_us": round(r.gdn_exposed_max_us, 4),
        "gdn_exposed_nonzero_pct": round(r.gdn_exposed_nonzero_pct, 2),
    }


def _compute_batch_scaling(sim: V50UnifiedSimulator, spec: ModelArchSpec, amode: str) -> List[Dict[str, Any]]:
    """Trace-driven batched evaluation (B=1,2,4,8) modeling expert coalescing & 24 MiB GDN capacity wall."""
    assert sim.loaded and sim.top8_ids is not None and sim.is_calib is not None
    cal_m = sim.is_calib
    test_seqs = np.where(~cal_m)[0]
    cfg_ref = _base_cfg(spec, "BatchRef")
    pin_res, bank_res = sim.get_placement(cfg_ref, calib_seq_mask=cal_m, calib_token_mask=sim.token_is_calib)
    cim_ev = sim._get_cim_eval(cfg_ref.macro_key, cfg_ref.hb_bw_per_channel_gbps, cfg_ref.nmp_channels)
    nmp_ev = sim._get_nmp_eval(cfg_ref.nmp_channels, cfg_ref.normal_channels, cfg_ref.hb_bw_per_channel_gbps)
    plan = cfg_ref.resolve_placement_plan(spec)

    L, E = sim.num_layers, sim.num_experts
    B_nmp = cfg_ref.nmp_channels
    layer_offsets = (np.arange(L, dtype=np.int32) * E)[None, :, None]
    pinned_mask = pin_res.pinned_mask
    not_pinned_mask = ~pinned_mask
    bank_map = bank_res.bank_map
    has_shadow = bank_res.has_shadow_bank
    shadow_bank_map = bank_res.shadow_bank_map
    area_24mb = compute_physical_area_and_static_power(
        "EvaCIM_SCR32_28nm", cfg_ref.weight_pool_mib, 1.0, 24.0, spec.num_gdn_layers > 0,
        gdn_logic_mm2_override=float(sim.yosys_v50["gdn_commit_1024lane_4cluster_projection"]["opensta_28nm_area_mm2"]) if spec.num_gdn_layers > 0 else 0.0,
    )

    from resispec_sim.physical_draft_hierarchy import StreamingDraftModel, audit_draft_safetensors
    draft_spec = audit_draft_safetensors(cfg_ref.draft_paradigm, spec, cfg_ref.draft_footprint_mode)
    stream_model = StreamingDraftModel(cim_ev=cim_ev, nmp_ev=nmp_ev, arch=spec, draft_spec=draft_spec)

    rows: List[Dict[str, Any]] = []
    # Fixed representative W=8 verification per request across concurrent batches B in (1, 2, 4, 8)
    w_req = 8
    max_rounds_per_group = 6

    for batch_b in (1, 2, 4, 8):
        m_tot = batch_b * w_req
        # Precompute target dense + lmhead + draft + probe once at batched width m_tot
        dn_l = dn_e = 0.0
        onchip_kv = spec.onchip_kv_tokens_capacity if spec.num_gdn_layers == 0 else 627
        for l in range(L):
            is_gdn_l = (spec.num_gdn_layers > 0) and ((l % 4) != 3)
            dl1, de1 = nmp_ev.eval_dense_target_layer(
                is_gdn=is_gdn_l, batch_w=m_tot, arch=spec, context_len=cfg_ref.context_len,
                use_onchip_kv_buffer=True, onchip_kv_tokens_override=onchip_kv,
            )
            dn_l += dl1
            dn_e += de1
        lm_l, lm_e = nmp_ev.eval_lm_head(m_tot, spec)
        # DFlash batch executes across B requests sharing loaded weights (effective amortized NMP batch m_tot)
        dr = stream_model.eval_draft_body(width=m_tot, plan=plan, f_cim_mhz=400.0)
        pr_l, pr_e = cim_ev.eval_probe_lookahead(m_tot, 4, spec.hidden_size, spec)

        # GDN capacity check (Qwen3.6 has 30 GDN layers, 15.0 MiB FP8 / 11.7188 MiB MXFP6 per request)
        n_gdn = spec.num_gdn_layers
        if n_gdn > 0:
            fp8_total_req_mib = float(batch_b) * 15.0
            mxfp6_total_req_mib = float(batch_b) * 11.71875
            # 24 MiB SRAM - 2.8711 MiB DeltaLog FIFO = 21.1289 MiB persistent state budget
            state_cap_mib = 24.0 - 2.8711
            fp8_overflow_mib = max(0.0, fp8_total_req_mib - state_cap_mib)
            mxfp6_overflow_mib = max(0.0, mxfp6_total_req_mib - state_cap_mib)
            # Off-chip state paging (read + write over 64 GB/s Normal HB channels at 3.2+0.88=4.08 pJ/bit)
            fp8_paging_ns = (2.0 * fp8_overflow_mib * 1024.0 * 1024.0 / (64.0 * 1e9)) * 1e9 if fp8_overflow_mib > 0 else 0.0
            fp8_paging_pj = (2.0 * fp8_overflow_mib * 1024.0 * 1024.0 * 8.0) * 4.08 if fp8_overflow_mib > 0 else 0.0
            mxfp6_paging_ns = (2.0 * mxfp6_overflow_mib * 1024.0 * 1024.0 / (64.0 * 1e9)) * 1e9 if mxfp6_overflow_mib > 0 else 0.0
            mxfp6_paging_pj = (2.0 * mxfp6_overflow_mib * 1024.0 * 1024.0 * 8.0) * 4.08 if mxfp6_overflow_mib > 0 else 0.0
        else:
            fp8_total_req_mib = mxfp6_total_req_mib = 0.0
            fp8_overflow_mib = mxfp6_overflow_mib = 0.0
            fp8_paging_ns = fp8_paging_pj = mxfp6_paging_ns = mxfp6_paging_pj = 0.0

        # LUT up to m_tot
        pin_l_arr = np.zeros(m_tot * 8 + 1, dtype=np.float64)
        pin_e_arr = np.zeros(m_tot * 8 + 1, dtype=np.float64)
        nmp_l_arr = np.zeros(m_tot * 8 + 1, dtype=np.float64)
        nmp_e_arr = np.zeros(m_tot * 8 + 1, dtype=np.float64)
        str_l_arr = np.zeros(m_tot * 8 + 1, dtype=np.float64)
        str_e_arr = np.zeros(m_tot * 8 + 1, dtype=np.float64)
        for m in range(1, m_tot * 8 + 1):
            pl, pe, _ = cim_ev.eval_expert_pinned(m, spec)
            nl, ne = nmp_ev.single_bank_expert_cost(m, spec)
            sl, se = nmp_ev.single_streamed_logic_expert_cost(m, spec)
            pin_l_arr[m], pin_e_arr[m] = pl, pe
            nmp_l_arr[m], nmp_e_arr[m] = nl, ne
            str_l_arr[m], str_e_arr[m] = sl, se

        n_groups = max(1, len(test_seqs) // batch_b)
        tot_tok = tot_rounds = 0
        tot_lat_fixed_ns = tot_en_fixed_pj = 0.0
        tot_lat_scaled_ns = tot_en_scaled_pj = 0.0
        tot_lat_mxfp6_ns = tot_en_mxfp6_pj = 0.0
        sum_cold_exp_layer = sum_hot_hits = sum_exp_toks = 0
        scaled_sram_mib = max(24.0, batch_b * 18.0) if n_gdn > 0 else 24.0
        area_sc = compute_physical_area_and_static_power(
            "EvaCIM_SCR32_28nm", cfg_ref.weight_pool_mib, 1.0, scaled_sram_mib, n_gdn > 0,
            gdn_logic_mm2_override=float(sim.yosys_v50["gdn_commit_1024lane_4cluster_projection"]["opensta_28nm_area_mm2"]) if n_gdn > 0 else 0.0,
        )

        for g_idx in range(n_groups):
            grp = test_seqs[g_idx * batch_b : (g_idx + 1) * batch_b]
            for r_step in range(max_rounds_per_group):
                win_slices = []
                acc_sum = 0
                for s_i in grp:
                    st = int(sim.seq_start[s_i])
                    ln = int(sim.seq_len[s_i])
                    plen = min(int(sim.prompt_len[s_i]), max(0, ln - w_req - 1))
                    off = plen + (r_step * 4) % max(1, ln - plen - w_req)
                    win_slices.append(sim.top8_ids[st + off : st + off + w_req])
                    if sim.has_coupled_dflash and sim.true_accept_len_16 is not None and sim.valid_anchor is not None and sim.valid_anchor[st + off]:
                        ak = min(w_req, max(1, int(sim.true_accept_len_16[st + off])))
                    else:
                        ak = 5
                    acc_sum += ak
                pooled = np.concatenate(win_slices, axis=0)  # [B*W, L, top_k]
                counts = np.bincount((layer_offsets + pooled).ravel(), minlength=L * E).reshape(L, E)
                hot_c = np.where(pinned_mask, counts, 0)
                cold_c = np.where(not_pinned_mask, counts, 0)
                sum_hot_hits += int(hot_c.sum())
                sum_exp_toks += int(counts.sum())
                sum_cold_exp_layer += int((cold_c > 0).sum())

                hl = pin_l_arr[hot_c].sum(axis=1) / max(1, cfg_ref.sram_cim_parallel_tiles)
                he = float(pin_e_arr[hot_c].sum())
                moe_l, moe_e, _, _ = sim._eval_cold_po2_spill_fast(
                    cold_c, hl, bank_map, has_shadow, shadow_bank_map,
                    nmp_l_arr, nmp_e_arr, str_l_arr, str_e_arr, B_nmp, cfg_ref.spill_budget,
                )

                mean_ak = max(1, min(w_req, int(round(acc_sum / batch_b))))
                raw_l_1 = 0.0
                gdn_l_on = gdn_e_on = 0.0
                if n_gdn > 0:
                    # B concurrent GDN commits pipelined behind batch draft
                    raw_l_1, en_1, _ = eval_v50_gdn_commit("rankk_fp8_24mb_sync", n_gdn, w_req, mean_ak, sim.yosys_v50, nmp_ev, 512.0, 0.0, "banked_1r1w")
                    gdn_l_on = max(0.0, float(batch_b) * raw_l_1 - dr.compute_latency_ns)
                    gdn_e_on = float(batch_b) * en_1

                base_round_ns = dr.total_latency_ns + pr_l + dn_l + lm_l + moe_l + 12.0
                base_round_pj = dr.total_energy_pj + pr_e + dn_e + lm_e + he + moe_e + 400.0

                # Fixed 24 MiB SRAM (off-chip GDN paging past 21.1 MiB)
                r_lat_fx = base_round_ns + gdn_l_on + fp8_paging_ns
                r_en_fx = base_round_pj + gdn_e_on + fp8_paging_pj + area_24mb["pkg_static_power_w"] * 1000.0 * r_lat_fx

                # Fixed 24 MiB MXFP6 (fits better at B=2)
                gdn_mx_l_1, gdn_mx_e_1, _ = eval_v50_gdn_commit("rankk_mxfp6_24mb_sync", n_gdn, w_req, mean_ak, sim.yosys_v50, nmp_ev, 512.0, 0.0, "banked_1r1w") if n_gdn > 0 else (0.0, 0.0, 0)
                gdn_l_mx = max(0.0, float(batch_b) * gdn_mx_l_1 - dr.compute_latency_ns)
                r_lat_mx = base_round_ns + gdn_l_mx + mxfp6_paging_ns
                r_en_mx = base_round_pj + float(batch_b) * gdn_mx_e_1 + mxfp6_paging_pj + area_24mb["pkg_static_power_w"] * 1000.0 * r_lat_mx

                r_lat_sc = base_round_ns + (max(0.0, raw_l_1 - dr.compute_latency_ns) if n_gdn > 0 else 0.0)
                r_en_sc = base_round_pj + gdn_e_on + area_sc["pkg_static_power_w"] * 1000.0 * r_lat_sc

                tot_tok += acc_sum
                tot_rounds += 1
                tot_lat_fixed_ns += r_lat_fx
                tot_en_fixed_pj += r_en_fx
                tot_lat_mxfp6_ns += r_lat_mx
                tot_en_mxfp6_pj += r_en_mx
                tot_lat_scaled_ns += r_lat_sc
                tot_en_scaled_pj += r_en_sc

        tps_fx = tot_tok / (tot_lat_fixed_ns * 1e-9)
        tps_mx = tot_tok / (tot_lat_mxfp6_ns * 1e-9)
        tps_sc = tot_tok / (tot_lat_scaled_ns * 1e-9)
        rows.append({
            "batch_size": batch_b,
            "total_verified_tokens": tot_tok,
            "total_rounds": tot_rounds,
            "distinct_cold_experts_per_layer_round": round(sum_cold_exp_layer / max(1, tot_rounds * L), 3),
            "gdn_state_footprint_fp8_mib": round(fp8_total_req_mib, 3),
            "gdn_state_overflow_fp8_mib": round(fp8_overflow_mib, 3),
            "gdn_state_overflow_mxfp6_mib": round(mxfp6_overflow_mib, 3),
            "fixed24mb_fp8_total_tps": round(tps_fx, 2),
            "fixed24mb_fp8_per_user_tps": round(tps_fx / batch_b, 2),
            "fixed24mb_fp8_per_user_tpot_ms": round(1000.0 * batch_b / max(1e-9, tps_fx), 4),
            "fixed24mb_fp8_tok_per_j": round(1000.0 / ((tot_en_fixed_pj * 1e-9) / tot_tok), 2),
            "fixed24mb_mxfp6_total_tps": round(tps_mx, 2),
            "scaled_sram_total_tps": round(tps_sc, 2),
            "scaled_sram_per_user_tps": round(tps_sc / batch_b, 2),
            "scaled_sram_tok_per_j": round(1000.0 / ((tot_en_scaled_pj * 1e-9) / tot_tok), 2),
            "scaled_sram_area_mm2": round(area_sc["total_area_mm2"], 3),
        })
    return rows


_FORK_SIMS_P0P1: Dict[str, V50UnifiedSimulator] = {}


def _p0p1_worker(job: Tuple[Tuple[Any, ...], str, V50SystemConfig, str]) -> Tuple[Tuple[Any, ...], V50SimulationResult]:
    sig, mkey, cfg, amode = job
    return sig, _FORK_SIMS_P0P1[mkey].evaluate_v50(cfg, amode)


def _cfg_sig(mkey: str, cfg: V50SystemConfig, amode: str) -> Tuple[Any, ...]:
    d = asdict(cfg)
    d.pop("name", None)
    return (mkey, amode, tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in d.items())))


class _ParallelBatchEval:
    def __init__(self, sims: Dict[str, V50UnifiedSimulator]) -> None:
        self.sims = sims
        self.cache: Dict[Tuple[Any, ...], V50SimulationResult] = {}

    def warm(self, jobs: List[Tuple[str, V50SystemConfig, str]]) -> None:
        global _FORK_SIMS_P0P1
        uniq: Dict[Tuple[Any, ...], Tuple[Tuple[Any, ...], str, V50SystemConfig, str]] = {}
        for mkey, cfg, amode in jobs:
            sig = _cfg_sig(mkey, cfg, amode)
            if sig not in self.cache and sig not in uniq:
                uniq[sig] = (sig, mkey, cfg, amode)
        if not uniq:
            return
        items = list(uniq.values())
        _FORK_SIMS_P0P1 = self.sims
        n_proc = min(28, max(1, (os.cpu_count() or 8)), len(items))
        with mp.get_context("fork").Pool(processes=n_proc) as pool:
            for sig, res in pool.map(_p0p1_worker, items):
                self.cache[sig] = res

    def get(self, mkey: str, cfg: V50SystemConfig, amode: str) -> V50SimulationResult:
        sig = _cfg_sig(mkey, cfg, amode)
        res = self.cache[sig]
        if res.config_name == cfg.name:
            return res
        dup = V50SimulationResult(**asdict(res))
        dup.config_name = cfg.name
        return dup


def main() -> None:
    t0 = time.time()
    print("[P0/P1 Audit] Loading simulators and hardware signoff JSONs...", flush=True)
    consolidated = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    yosys_v50 = load_yosys_v50_params()
    gdn_mm2_ov = float(yosys_v50["gdn_commit_1024lane_4cluster_projection"]["opensta_28nm_area_mm2"])

    sim_q36 = V50UnifiedSimulator(QWEN36_35B_SPEC, Q36_TRACE, consolidated_benchmarks=consolidated, dataset_label="Qwen3.6-35B-A3B")
    sim_q30 = V50UnifiedSimulator(QWEN3_30B_A3B_SPEC, Q30_TRACE, consolidated_benchmarks=consolidated, dataset_label="Qwen3-30B-A3B")
    beval = _ParallelBatchEval({"qwen36_35b": sim_q36, "qwen3_30b": sim_q30})

    # Pre-build ALL simulation jobs and execute in parallel across fork pool
    all_jobs: List[Tuple[str, V50SystemConfig, str]] = []

    port_cfgs = [
        ("FP8_Banked1R1W_1024L", "rankk_fp8_24mb_async", "banked_1r1w"),
        ("FP8_DP8T_1R1W_1024L", "rankk_fp8_24mb_async", "dp_8t_1r1w"),
        ("FP8_SinglePort_1RW6T_1024L", "rankk_fp8_24mb_async", "single_port_1rw_6t"),
        ("MXFP6_Banked1R1W_1024L", "rankk_mxfp6_24mb_async", "banked_1r1w"),
        ("MXFP6_Banked1R1W_1312L_82Slices", "rankk_mxfp6_1312lane_async", "banked_1r1w"),
    ]
    for lbl, gmode, pmode in port_cfgs:
        all_jobs.append(("qwen36_35b", _base_cfg(QWEN36_35B_SPEC, lbl, gdn_state_mode=gmode, gdn_sram_port_mode=pmode), "qwen36_dflash_b16"))

    p03_meta: Dict[str, Any] = {}
    p03_job_defs: List[Tuple[str, str, int, str, V50SystemConfig]] = []
    for mkey, spec_m, amode in [("qwen36_35b", QWEN36_35B_SPEC, "qwen36_dflash_b16"), ("qwen3_30b", QWEN3_30B_A3B_SPEC, "qwen3_30b_dflash_b16")]:
        has_gdn = spec_m.num_gdn_layers > 0
        gov = gdn_mm2_ov if has_gdn else 0.0
        a_target = compute_physical_area_and_static_power(
            "EvaCIM_SCR32_28nm", 18.0, 1.0, 24.0, has_gdn, gov, gdn_sram_port_mode="banked_1r1w",
        )["total_area_mm2"]
        sram_iso_d = _solve_iso_area_state_sram(a_target, "EvaCIM_SCR32_28nm", 0.0, 1.0, has_gdn, "banked_1r1w", True, "cim", 16, gov)
        hot_iso_e = _solve_iso_area_hot_6t_mib(a_target, "EvaCIM_SCR32_28nm", 1.0, 24.0, has_gdn, "banked_1r1w", 16, gov)
        sram_iso_f20 = _solve_iso_area_state_sram(a_target, "EvaCIM_SCR32_28nm", 0.0, 1.0, has_gdn, "banked_1r1w", True, "cim", 20, gov)
        sram_iso_f24 = _solve_iso_area_state_sram(a_target, "EvaCIM_SCR32_28nm", 0.0, 1.0, has_gdn, "banked_1r1w", True, "cim", 24, gov)
        p03_meta[mkey] = {
            "arch_a_target_area_mm2": a_target,
            "arch_d_iso_state_sram_mib": sram_iso_d,
            "arch_e_iso_hot_6t_mib": hot_iso_e,
            "arch_f20_iso_state_sram_mib": sram_iso_f20,
            "arch_f24_iso_state_sram_mib": sram_iso_f24,
        }
        for ctx in (2048, 8192, 16384, 32768):
            arch_defs = [
                ("Arch_A: 18MiB fc-CIM + 16ch NMP", _base_cfg(spec_m, "Arch_A", context_len=ctx)),
                ("Arch_B: 0MiB All-NMP (16ch, 24MiB SRAM)", _base_cfg(spec_m, "Arch_B", weight_pool_mib=0.0, probe_in_6t_sram=True, context_len=ctx)),
                ("Arch_C: 18MiB 6T+DigitalMAC (16ch)", _base_cfg(spec_m, "Arch_C", weight_pool_mib=18.0, hot_sram_mode="conventional_6t_mac", probe_in_6t_sram=True, context_len=ctx)),
                ("Arch_D: IsoArea All-NMP + ExpKV SRAM", _base_cfg(spec_m, "Arch_D", weight_pool_mib=0.0, probe_in_6t_sram=True, state_sram_mib_override=sram_iso_d, context_len=ctx)),
                ("Arch_E: IsoArea All-NMP + Hot6T Cache", _base_cfg(spec_m, "Arch_E", weight_pool_mib=hot_iso_e, allocation_policy="hot_only", hot_sram_mode="conventional_6t_mac", probe_in_6t_sram=True, context_len=ctx)),
                ("Arch_F20: 0MiB All-NMP (20ch, 24MiB SRAM)", _base_cfg(spec_m, "Arch_F20", weight_pool_mib=0.0, probe_in_6t_sram=True, nmp_channels=20, context_len=ctx)),
                ("Arch_F20_Iso: IsoArea 20ch + ExpKV", _base_cfg(spec_m, "Arch_F20_Iso", weight_pool_mib=0.0, probe_in_6t_sram=True, nmp_channels=20, state_sram_mib_override=sram_iso_f20, context_len=ctx)),
                ("Arch_F24_Iso: IsoArea 24ch + ExpKV", _base_cfg(spec_m, "Arch_F24_Iso", weight_pool_mib=0.0, probe_in_6t_sram=True, nmp_channels=24, state_sram_mib_override=sram_iso_f24, context_len=ctx)),
            ]
            for label, cfg in arch_defs:
                p03_job_defs.append((mkey, amode, ctx, label, cfg))
                all_jobs.append((mkey, cfg, amode))

    cfg_p1_primary = _base_cfg(QWEN36_35B_SPEC, "Primary_18MiB_CIM_NMP")
    cfg_p1_q30 = _base_cfg(QWEN3_30B_A3B_SPEC, "Primary_Q30_18MiB_CIM_NMP")
    all_jobs.append(("qwen36_35b", cfg_p1_primary, "qwen36_dflash_b16"))
    all_jobs.append(("qwen3_30b", cfg_p1_q30, "qwen3_30b_dflash_b16"))

    gdn_tail_cfgs = [
        ("offchip_dram_sync", "offchip_dram", "banked_1r1w"),
        ("seq_sram_24mb_sync", "seq_sram_24mb", "banked_1r1w"),
        ("deltalog_periodic_sync_arXiv2608", "deltalog_periodic_sync", "banked_1r1w"),
        ("rankk_fp8_sync", "rankk_fp8_24mb_sync", "banked_1r1w"),
        ("rankk_fp8_dual33mb_sync", "rankk_fp8_dual33mb_sync", "banked_1r1w"),
        ("rankk_fp8_async_1RW_6T", "rankk_fp8_24mb_async", "single_port_1rw_6t"),
        ("rankk_fp8_async_Banked1R1W", "rankk_fp8_24mb_async", "banked_1r1w"),
        ("rankk_mxfp6_1024L_async", "rankk_mxfp6_24mb_async", "banked_1r1w"),
        ("rankk_mxfp6_1312L_async", "rankk_mxfp6_1312lane_async", "banked_1r1w"),
    ]
    for lbl, gm, pm in gdn_tail_cfgs:
        all_jobs.append(("qwen36_35b", _base_cfg(QWEN36_35B_SPEC, lbl, gdn_state_mode=gm, gdn_sram_port_mode=pm), "qwen36_dflash_b16"))

    p12_defs = []
    for mkey, spec_m, amode in [("qwen36_35b", QWEN36_35B_SPEC, "qwen36_dflash_b16"), ("qwen3_30b", QWEN3_30B_A3B_SPEC, "qwen3_30b_dflash_b16")]:
        c_hw = _base_cfg(spec_m, "HW_RA_PRISM_0.012us")
        p12_defs.append((mkey, amode, "HW_RA_PRISM_250MHz", 0.012, c_hw, None))
        all_jobs.append((mkey, c_hw, amode))
        for lat_us, en_pj in ((0.5, 15000.0), (2.0, 60000.0), (5.0, 150000.0), (15.0, 450000.0)):
            c_fp = _base_cfg(spec_m, f"OnChip_RISCV_{lat_us}us", scheduler_policy="fine_prism", device_ctrl_latency_us=lat_us, device_ctrl_energy_pj=en_pj)
            c_ra = _base_cfg(spec_m, f"SW_RAPRISM_Equiv_{lat_us}us", ctrl_eval_latency_ns=lat_us * 1000.0, ctrl_eval_energy_pj=en_pj)
            p12_defs.append((mkey, amode, f"Device_RISCV_FinePRISM_{lat_us}us", lat_us, c_fp, c_hw))
            p12_defs.append((mkey, amode, f"Device_SW_RAPRISM_{lat_us}us", lat_us, c_ra, c_hw))
            all_jobs.extend([(mkey, c_fp, amode), (mkey, c_ra, amode)])
        for pen in (0.08, 0.15, 0.25, 0.40):
            c_hs = _base_cfg(spec_m, f"HostSync_{int(pen*100)}pct", scheduler_policy="vanilla_prism_sync", host_sync_penalty_ratio=pen)
            p12_defs.append((mkey, amode, f"Host_Sync_{int(pen*100)}pct", None, c_hs, c_hw))
            all_jobs.append((mkey, c_hs, amode))

    for bw_ch in (12.8, 16.0, 19.2, 20.8):
        all_jobs.append(("qwen36_35b", _base_cfg(QWEN36_35B_SPEC, f"NMP_BW_{bw_ch}", hb_bw_per_channel_gbps=bw_ch), "qwen36_dflash_b16"))
        all_jobs.append(("qwen36_35b", _base_cfg(QWEN36_35B_SPEC, f"W8_BW_{bw_ch}", scheduler_policy="static", static_width=8, hb_bw_per_channel_gbps=bw_ch), "qwen36_dflash_b16"))
    for lbl, f_ctrl, pwr_mult in (("Slow_SS_Corner", 187.5, 1.25), ("Nominal_TT", 250.0, 1.00), ("Fast_FF_Corner", 312.5, 0.75)):
        all_jobs.append(("qwen36_35b", _base_cfg(QWEN36_35B_SPEC, lbl, f_ctrl_mhz=f_ctrl, ctrl_eval_energy_pj=399.9324 * pwr_mult), "qwen36_dflash_b16"))

    print(f"[P0/P1 Audit] Executing {len(all_jobs)} evaluations across 28-worker fork pool...", flush=True)
    beval.warm(all_jobs)
    print(f"[P0/P1 Audit] Pool completed {len(beval.cache)} unique scenarios in {time.time()-t0:.1f}s!", flush=True)

    # 1. P0-2 & P0-6
    p02_rows = []
    for lbl, gmode, pmode in port_cfgs:
        r = beval.get("qwen36_35b", _base_cfg(QWEN36_35B_SPEC, lbl, gdn_state_mode=gmode, gdn_sram_port_mode=pmode), "qwen36_dflash_b16")
        sram_part = QWEN36_35B_SPEC.deltalog_sram_breakdown(16, "mxfp6" if "mxfp6" in gmode else "fp8")
        c = _compact(r)
        c.update({
            "slices": 82 if "1312" in gmode else 64,
            "lanes": 1312 if "1312" in gmode else 1024,
            "multipliers_8x8": (82 if "1312" in gmode else 64) * 16 * 9,
            "agg_sram_bw_gbps": 512.0 if pmode == "single_port_1rw_6t" else 1024.0,
            "committed_state_mib": sram_part["committed_state_mib"],
            "deltalog_mib": sram_part["deltalog_mib"],
            "hybrid_kv_mib": sram_part["hybrid_kv_mib"],
            "hybrid_kv_tokens": int(sram_part["hybrid_kv_tokens"]),
        })
        p02_rows.append(c)

    # 2. P0-3
    p03_results: Dict[str, Any] = {}
    for mkey in ("qwen36_35b", "qwen3_30b"):
        spec_m = QWEN36_35B_SPEC if mkey == "qwen36_35b" else QWEN3_30B_A3B_SPEC
        ctx_rows: List[Dict[str, Any]] = []
        for mk_i, amode, ctx, label, cfg in p03_job_defs:
            if mk_i != mkey:
                continue
            r = beval.get(mkey, cfg, amode)
            c = _compact(r)
            c["arch_label"] = label
            c["context_len"] = ctx
            c["state_sram_mib"] = cfg.effective_state_sram_mb(spec_m)
            c["nmp_channels"] = cfg.nmp_channels
            c["speedup_vs_arch_a"] = 1.0
            ctx_rows.append(c)
        for ctx in (2048, 8192, 16384, 32768):
            ref_a_tps = next(x["throughput_tok_s"] for x in ctx_rows if x["context_len"] == ctx and x["arch_label"].startswith("Arch_A"))
            for x in ctx_rows:
                if x["context_len"] == ctx:
                    x["speedup_vs_arch_a"] = round(x["throughput_tok_s"] / max(1e-9, ref_a_tps), 4)
        p03_results[mkey] = {**p03_meta[mkey], "rows": ctx_rows}

    # 3. P0-4
    hil = json.loads((HW_DIR / "live_qwen36_verilator_hil.json").read_text(encoding="utf-8"))
    par = json.loads((HW_DIR / "verilator_e2e_soc_parity.json").read_text(encoding="utf-8"))
    sig = json.loads((HW_DIR / "asic_fpga_signoff_summary.json").read_text(encoding="utf-8"))
    r_p1_primary = beval.get("qwen36_35b", cfg_p1_primary, "qwen36_dflash_b16")
    r_p1_q30 = beval.get("qwen3_30b", cfg_p1_q30, "qwen3_30b_dflash_b16")

    hil_total_cyc = sum(p["pmu_500mhz"]["total_cycles"] for p in hil["prompts"])
    p04_tiers = {
        "tier1_cpu_verilator_cosim_wallclock": {
            "metric_name": "Host BF16 CPU + Verilator HIL Co-Simulation Wall-Clock",
            "total_tokens": int(hil["total_verified_tokens"]),
            "wall_time_s": float(hil["wall_time_s"]),
            "throughput_tok_s": round(float(hil["total_verified_tokens"]) / max(1e-6, float(hil["wall_time_s"])), 4),
            "note": "Includes 35B PyTorch CPU forward passes across 40 layers + DFlash-6L + Verilator subprocess overhead",
        },
        "tier2_verilator_rtl_replay_rate": {
            "metric_name": "Verilator Cycle-Exact Sub-Slice Replay Throughput",
            "q36_verilator_500mhz_cycle_tps": next(x["verilator_rtl_tps"] for x in par["qwen36_35b_verilator_replay"] if x["config_name"] == "Ours_v50_Lat_FP8_Async"),
            "hil_wall_s": float(hil["wall_time_s"]),
            "hil_total_500mhz_cycles_simulated": int(hil_total_cyc),
        },
        "tier3_projected_accelerator_throughput": {
            "hil_500mhz_cycle_projection_tps": float(hil["mean_verilator_hil_tps"]),
            "full_system_28nm_model_q36_tps": round(r_p1_primary.throughput_tok_s, 3),
            "full_system_28nm_model_q30_tps": round(r_p1_q30.throughput_tok_s, 3),
            "note": "Non-silicon analytical & cycle-projected throughput assuming 400 MHz CIM / 500 MHz NMP / 250 MHz 28nm ctrl",
        },
        "tier4_silicon_and_fpga_measured": {
            "asic_tapeout_measured_tok_s": "N/A (No physical ASIC tape-out; cross-PDK Nangate45 GDSII & Sky130/ASAP7/28nm interpolation only)",
            "ecp5_85f_fpga_bitstream_bytes": int(sig["ecp5_85k_fpga"]["resispec_soc_top_v5"]["bitstream_bytes"]),
            "ecp5_85f_fpga_post_route_fmax_mhz": float(sig["ecp5_85k_fpga"]["resispec_soc_top_v5"]["post_route_fmax_mhz"]),
            "nangate45_gdn_post_route_fmax_mhz": float(sig["nangate45_pnr_and_gdsii"]["gdn_rankk_commit_v5"]["fmax_mhz"]),
            "nangate45_top_post_route_fmax_mhz": float(sig["nangate45_pnr_and_gdsii"]["resispec_soc_top_v5"]["fmax_mhz"]),
            "rtl_signoff_scope": "Single-clock (clk) synthesizable control & state-transaction subsystem (204-pin); multi-clock async CDC left as future work",
        },
    }

    # 4. P0-5 & P1-4
    p05_p14_rows = [_compact(beval.get("qwen36_35b", _base_cfg(QWEN36_35B_SPEC, lbl, gdn_state_mode=gm, gdn_sram_port_mode=pm), "qwen36_dflash_b16")) for lbl, gm, pm in gdn_tail_cfgs]

    # 5. P1-1
    p11_ledger = {}
    for mkey, r_m in [("qwen36_35b", r_p1_primary), ("qwen3_30b", r_p1_q30)]:
        tot_e = float(r_m.total_energy_mj)
        tot_s = float(r_m.total_latency_ms) * 1e-3
        eb = r_m.energy_breakdown_mj
        shares = {k: round(100.0 * float(v) / max(1e-12, tot_e), 4) for k, v in eb.items()}
        powers_w = {k: round((float(v) * 1e-3) / max(1e-12, tot_s), 5) for k, v in eb.items()}
        p11_ledger[mkey] = {
            "total_tokens": r_m.total_tokens,
            "total_rounds": r_m.total_rounds,
            "total_latency_ms": round(r_m.total_latency_ms, 4),
            "throughput_tok_s": round(r_m.throughput_tok_s, 3),
            "total_energy_mj": round(tot_e, 4),
            "energy_per_tok_mj": round(r_m.energy_per_tok_mj, 5),
            "avg_power_w": round(r_m.avg_power_w, 4),
            "logic_static_power_w": round(r_m.logic_static_power_w, 5),
            "dram_bg_power_w": round(r_m.pkg_static_power_w - r_m.logic_static_power_w, 5),
            "component_energy_mj": {k: round(float(v), 5) for k, v in eb.items()},
            "component_energy_share_pct": shares,
            "component_avg_power_w": powers_w,
            "energy_share_sum_pct": round(sum(shares.values()), 4),
            "power_sum_w": round(sum(powers_w.values()), 4),
        }
        assert abs(sum(eb.values()) - tot_e) < 1e-3, f"Energy closure mismatch for {mkey}"

    # 6. P1-2
    p12_rows = []
    for mkey, amode, ctrl_type, lat_us, cfg, c_hw in p12_defs:
        r = beval.get(mkey, cfg, amode)
        r_hw = r if c_hw is None else beval.get(mkey, c_hw, amode)
        p12_rows.append({
            "model": mkey, "ctrl_type": ctrl_type, "ctrl_lat_us": lat_us, **_compact(r),
            "slowdown_pct": 0.0 if c_hw is None else round(100.0 * (r_hw.throughput_tok_s - r.throughput_tok_s) / r_hw.throughput_tok_s, 3),
        })

    # 7. P1-5
    sens_density = []
    for scale in (0.80, 1.00, 1.20, 1.30):
        ap = compute_physical_area_and_static_power("EvaCIM_SCR32_28nm", 18.0, 1.0, 24.0, True, gdn_mm2_ov)
        macro_delta = (ap["cim_weight_area_mm2"] + ap["probe_area_mm2"] + ap["state_sram_area_mm2"]) * (scale - 1.0) * 1.15
        pert_area = round(ap["total_area_mm2"] + macro_delta, 3)
        sens_density.append({"macro_density_scale": scale, "total_area_mm2": pert_area, "ours_tps_per_mm2": round(r_p1_primary.throughput_tok_s / pert_area, 4)})

    sens_nmp_bw = []
    for bw_ch in (12.8, 16.0, 19.2, 20.8):
        r_b = beval.get("qwen36_35b", _base_cfg(QWEN36_35B_SPEC, f"NMP_BW_{bw_ch}", hb_bw_per_channel_gbps=bw_ch), "qwen36_dflash_b16")
        r_w8 = beval.get("qwen36_35b", _base_cfg(QWEN36_35B_SPEC, f"W8_BW_{bw_ch}", scheduler_policy="static", static_width=8, hb_bw_per_channel_gbps=bw_ch), "qwen36_dflash_b16")
        sens_nmp_bw.append({
            "hb_bw_per_channel_gbps": bw_ch, "aggregate_nmp_bw_gbps": round(16.0 * bw_ch, 1),
            "ours_tps": round(r_b.throughput_tok_s, 3), "static_w8_tps": round(r_w8.throughput_tok_s, 3),
            "ours_vs_static_w8_speedup": round(r_b.throughput_tok_s / max(1e-9, r_w8.throughput_tok_s), 4), "ours_tok_per_j": round(r_b.tok_per_j, 3),
        })

    sens_pdk_corner = []
    for lbl, f_ctrl, pwr_mult in (("Slow_SS_Corner", 187.5, 1.25), ("Nominal_TT", 250.0, 1.00), ("Fast_FF_Corner", 312.5, 0.75)):
        r_c = beval.get("qwen36_35b", _base_cfg(QWEN36_35B_SPEC, lbl, f_ctrl_mhz=f_ctrl, ctrl_eval_energy_pj=399.9324 * pwr_mult), "qwen36_dflash_b16")
        alt_pkg_w = r_c.logic_static_power_w * pwr_mult + (r_c.pkg_static_power_w - r_c.logic_static_power_w)
        lat_s = r_c.total_latency_ms * 1e-3
        alt_en_mj = r_c.total_energy_mj + (alt_pkg_w - r_c.pkg_static_power_w) * 1000.0 * lat_s
        alt_e_tok = alt_en_mj / r_c.total_tokens
        sens_pdk_corner.append({
            "corner": lbl, "f_ctrl_mhz": f_ctrl, "power_scale": pwr_mult,
            "tps": round(r_c.throughput_tok_s, 3), "energy_per_tok_mj": round(alt_e_tok, 5), "tok_per_j": round(1000.0 / alt_e_tok, 3),
        })

    # -----------------------------------------------------------------------
    # 8. P1-6 Batch Size Scaling (B = 1, 2, 4, 8)
    # -----------------------------------------------------------------------
    print("[P1-6] Evaluating batch size scaling (B = 1, 2, 4, 8) and 24 MiB GDN capacity wall...", flush=True)
    p16_batch = {
        "qwen36_35b": _compute_batch_scaling(sim_q36, QWEN36_35B_SPEC, "qwen36_dflash_b16"),
        "qwen3_30b": _compute_batch_scaling(sim_q30, QWEN3_30B_A3B_SPEC, "qwen3_30b_dflash_b16"),
    }

    payload = {
        "meta": {
            "elapsed_sec": round(time.time() - t0, 2),
            "simulator": "V50UnifiedSimulator (EvaCIM_SCR32_28nm + OpenSTA 4.5536 mm2 + Banked-1R1W)",
        },
        "p0_2_and_p0_6_sram_port_and_mxfp6_ledger": p02_rows,
        "p0_3_iso_area_all_nmp_design_space": p03_results,
        "p0_4_four_tier_throughput_accounting": p04_tiers,
        "p0_5_and_p1_4_deltalog_and_tail_stall": p05_p14_rows,
        "p1_1_complete_nmp_energy_power_ledger": p11_ledger,
        "p1_2_controller_latency_comparison": p12_rows,
        "p1_5_parameter_sensitivity": {
            "density_uncertainty": sens_density,
            "nmp_bandwidth_sweep": sens_nmp_bw,
            "cross_pdk_28nm_corners": sens_pdk_corner,
        },
        "p1_6_batch_size_scaling": p16_batch,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P0/P1 Audit] Wrote {OUT_PATH} in {payload['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

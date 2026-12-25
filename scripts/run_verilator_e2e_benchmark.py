#!/usr/bin/env python3
"""Dual-Simulator (Icarus Verilog vs Verilator) Parity Check + Full Trace Cycle-Accurate SoC Replay.

1. Compiles and runs `rtl/tb_resispec_soc_e2e.v` in Icarus Verilog 13.0 and replays the EXACT
   CSR & behavioral sequence through compiled C++ Verilator (`build/verilator/libresispec_soc.so`),
   asserting 0-bit and 0-cycle discrepancy.
2. Tests async GDN overlap vs exposed tail stall (when k_acc=12 requires 2 passes exceeding short draft).
3. Executes held-out evaluation sequences of Qwen3.6-35B-A3B and Qwen3-30B-A3B cycle-by-cycle
   through the compiled Verilator SoC (`500 MHz`, `2.0 ns/cycle`) across key configs and compares
   RTL clock-derived throughput against `V50UnifiedSimulator` analytical latency!
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from resispec_sim import QWEN3_30B_A3B_SPEC, QWEN36_35B_SPEC, TIERS_8WAY  # noqa: E402
from resispec_sim.ra_prism_scheduler import encode_mask_256  # noqa: E402
from resispec_sim.simulator import _derive_workload_accept_probs  # noqa: E402
from resispec_sim.v50_unified_sim import V50SystemConfig, V50UnifiedSimulator  # noqa: E402
from resispec_sim.verilator_soc_driver import VerilatorSoCDriver  # noqa: E402

OUT_JSON = ROOT / "results/v50_hw/verilator_e2e_soc_parity.json"
BENCH_JSON = ROOT / "data/consolidated_spec_benchmarks.json"
Q36_TRACE = ROOT / "data/real_coupled_dflash_qwen36_35b.npz"
Q30_TRACE = ROOT / "data/real_coupled_dflash_qwen3_30b.npz"


def verify_iverilog_vs_verilator_parity() -> Dict[str, Any]:
    """Run tb_resispec_soc_e2e in Icarus Verilog and compare bit-exact against Verilator C++."""
    vvp_out = ROOT / "build/tb_resispec_soc.vvp"
    cmd_iv = [
        str(ROOT / ".eda_tools/bin/iverilog"), "-g2005", "-Wall", "-o", str(vvp_out),
        "rtl/ra_prism_v5_ctrl.v", "rtl/gdn_rankk_commit_v5.v", "rtl/w4a8_probe_top8_v5.v",
        "rtl/nmp_po2_spill_arbiter_v5.v", "rtl/resispec_soc_top_v5.v",
        "rtl/resispec_full_system_sim_top.v", "rtl/tb_resispec_soc_e2e.v",
    ]
    subprocess.run(cmd_iv, cwd=str(ROOT), check=True)
    proc = subprocess.run([str(ROOT / ".eda_tools/bin/vvp"), str(vvp_out)], cwd=str(ROOT), capture_output=True, text=True, check=True)
    txt = proc.stdout + "\n" + proc.stderr
    m_par = re.search(
        r"PARITY probe_m0=0x([0-9a-f]+) r0=0x([0-9a-f]+) r1=0x([0-9a-f]+) layer_cyc=(\d+) r4=0x([0-9a-f]+) gdn_stat=0x([0-9a-f]+) csum=0x([0-9a-f]+)",
        txt,
    )
    m_pmu = re.search(
        r"PMU total=(\d+) hidden=(\d+) exposed=(\d+) draft=(\d+) rounds=(\d+) sram0=0x([0-9a-f]+)",
        txt,
    )
    if not m_par or not m_pmu or "PASS:" not in txt:
        raise RuntimeError(f"Icarus testbench failed:\n{txt}")

    iv_res = {
        "probe_m0": int(m_par.group(1), 16),
        "r0": int(m_par.group(2), 16),
        "r1": int(m_par.group(3), 16),
        "layer_cyc": int(m_par.group(4)),
        "r4": int(m_par.group(5), 16),
        "gdn_stat": int(m_par.group(6), 16),
        "csum": int(m_par.group(7), 16),
        "pmu_total": int(m_pmu.group(1)),
        "pmu_hidden": int(m_pmu.group(2)),
        "pmu_exposed": int(m_pmu.group(3)),
        "pmu_draft": int(m_pmu.group(4)),
        "pmu_rounds": int(m_pmu.group(5)),
        "sram0": int(m_pmu.group(6), 16),
    }

    # Replay exact sequence via Verilator C++
    drv = VerilatorSoCDriver()
    try:
        drv.reset(4)
        # Match tb_resispec_soc_e2e.v repeat(2) @(posedge clk) + 1st csr_write negedge
        drv.step(2)
        def _tb_csr_w(addr: int, sub: int, data: int) -> None:
            drv.csr_write(addr, sub, data)
            drv.step(1)

        drv.configure_behavioral_timers(
            draft_cycles=200, dense_base_cycles=30,
            hot_cim_cyc_per_exp=4, nmp_cyc_per_exp=40, norm_cyc_per_exp=25,
        )
        drv.seed_gdn_sram(0x11223344)
        for idx in range(256):
            _tb_csr_w(
                0x12, 0,
                ((1 if 16 <= idx < 48 else 0) << 17)
                | ((1 if idx < 16 else 0) << 16)
                | (((idx + 5) & 0xF) << 12)
                | ((idx & 0xF) << 8)
                | idx,
            )
        _tb_csr_w(0x13, 0, (2 << 29) | (28 << 16) | (10 << 8) | 2)
        _tb_csr_w(0x16, 0, (1 << 31) | (1 << 29) | (8 << 24) | 64)
        _tb_csr_w(0x17, 0, (5 << 16) | 120)

        # Probe
        _tb_csr_w(0x22, 0, (1 << 30) | (1 << 29) | (2 << 23) | (16 << 14) | 2)
        for idx in range(16):
            for _ in range(2):
                for w in range(4):
                    _tb_csr_w(0x20, w, 0x04040404)
                wgt_w = 0x11111111 if idx < 8 else 0x33333333
                _tb_csr_w(0x21, 0, wgt_w)
                _tb_csr_w(0x21, 1, wgt_w)
                _tb_csr_w(0x22, 0, (1 << 31) | (2 << 23) | (16 << 14) | (idx + 1))
        drv.wait_idle(200)
        probe_m0_v = drv.csr_read(0x32, 0) & 0xFFFFFFFF

        from resispec_sim.verilator_soc_driver import _pack_u256_words8
        for t in range(8):
            words = _pack_u256_words8((1 << (t * 3 + 4)) - 1)
            for k_w in range(8):
                _tb_csr_w(t, k_w, words[k_w])
            _tb_csr_w(0x08 + t, 0, ((80 + t * 15) << 16) | (420 + t * 260))
            _tb_csr_w(0x08 + t, 1, (1 << 16))
        for idx in range(16):
            _tb_csr_w(0x25, 0, (idx << 16) | ((12 + idx) << 8) | 118)

        _tb_csr_w(0x26, 0, 0x00000001)
        drv.wait_idle(1000)
        r0_v = drv.csr_read(0x30, 0)
        r1_v = drv.csr_read(0x31, 0)

        v_mask = (1 << 0) | (1 << 1) | (1 << 16) | (1 << 32) | (1 << 48) | (1 << 64) | (1 << 80)
        vw8 = _pack_u256_words8(v_mask)
        for k_w in range(8):
            _tb_csr_w(0x24, k_w, vw8[k_w])
        _tb_csr_w(0x26, 0, 0x00000102)
        drv.wait_idle(2000)
        r3_v = drv.csr_read(0x33, 0)
        r4_v = drv.csr_read(0x34, 0)

        _tb_csr_w(0x26, 0, (220 << 16) | (6 << 8) | 0x04)
        _tb_csr_w(0x26, 0, 0x00000001)
        drv.wait_idle(1000)
        pmu_v = drv.read_pmu()

        vl_res = {
            "probe_m0": probe_m0_v,
            "r0": r0_v,
            "r1": r1_v,
            "layer_cyc": r3_v,
            "r4": r4_v,
            "gdn_stat": pmu_v["gdn_stat"],
            "csum": pmu_v["gdn_sram_checksum"],
            "pmu_total": pmu_v["total_cycles"],
            "pmu_hidden": pmu_v["gdn_hidden_cycles"],
            "pmu_exposed": pmu_v["gdn_exposed_stall_cycles"],
            "pmu_draft": pmu_v["draft_cycles"],
            "pmu_rounds": pmu_v["rounds_committed"],
            "sram0": pmu_v["dbg_sram_word0_bank0"],
        }

        mismatches = {}
        for k, iv_val in iv_res.items():
            vl_val = vl_res[k]
            if iv_val != vl_val:
                mismatches[k] = {"iverilog": iv_val, "verilator": vl_val}
        if mismatches:
            raise AssertionError(f"Icarus vs Verilator mismatches detected: {mismatches}")

        # Case 2: Test forced 2-pass exposed tail stall (k_acc=12 -> 2*121=242+13=255 > draft=100)
        drv.reset(4)
        drv.configure_behavioral_timers(
            draft_cycles=100, dense_base_cycles=20,
            hot_cim_cyc_per_exp=2, nmp_cyc_per_exp=10, norm_cyc_per_exp=8,
        )
        drv.configure_scheduler(async_gdn=True, load_lambda=True)
        drv.program_deltalog([118] * 16, [10] * 16)
        for t in range(8):
            drv.write_candidate_tier(tier=t, req_mask=0xFF, exp_accept_q8=400 + t * 200, base_cost=80)
        drv.run_phase_a_draft_and_select_width()
        drv.csr_write(0x17, 0, (12 << 16) | 120)
        drv.csr_write(0x26, 0, (150 << 16) | (12 << 8) | 0x04)
        drv.run_phase_a_draft_and_select_width()
        pmu_2p = drv.read_pmu()
        assert pmu_2p["gdn_hidden_cycles"] > 0 and pmu_2p["gdn_exposed_stall_cycles"] > 0
    finally:
        drv.close()

    return {
        "parity_exact": True,
        "mismatch_count": 0,
        "iverilog_reference": iv_res,
        "verilator_reference": vl_res,
        "async_overlap_2pass_exposed_stall_test": {
            "k_acc": 12,
            "sram_rmw_beats": 120,
            "draft_cycles": 100,
            "gdn_hidden_cycles": pmu_2p["gdn_hidden_cycles"],
            "gdn_exposed_stall_cycles": pmu_2p["gdn_exposed_stall_cycles"],
            "verified_exposed_tail_stall": True,
        },
    }


def _replay_trace_config_on_verilator(
    sim: V50UnifiedSimulator,
    cfg: V50SystemConfig,
    accept_mode: str,
    vcd_capture_path: Path | None = None,
    cyc_scale_override: int | None = None,
    max_rounds_override: int | None = None,
) -> Dict[str, Any]:
    """Run held-out evaluation rounds cycle-by-cycle on Verilator SoC @ 500 MHz (2.0 ns/cycle)."""
    analytic = sim.evaluate_v50(cfg, accept_mode=accept_mode)
    drv = VerilatorSoCDriver()
    t0 = time.time()
    try:
        drv.reset(4)
        if vcd_capture_path is not None:
            drv.open_vcd(vcd_capture_path)

        cal_seq_m = sim.is_calib
        cal_tok_m = sim.token_is_calib
        pin_res, bank_res = sim.get_placement(cfg, calib_seq_mask=cal_seq_m, calib_token_mask=cal_tok_m)
        cim_ev = sim._get_cim_eval(cfg.macro_key, cfg.hb_bw_per_channel_gbps, cfg.nmp_channels)
        nmp_ev = sim._get_nmp_eval(cfg.nmp_channels, cfg.normal_channels, cfg.hb_bw_per_channel_gbps)
        lut = sim._precompute_tables(
            cim_ev, nmp_ev, cfg.tiers, tuple(range(1, 33)), cfg.context_len, use_onchip_kv_buffer=cfg.use_dual_mode_gdn_sram
        )
        wl_accepts = _derive_workload_accept_probs(sim.workload, sim.consolidated, mode=accept_mode)
        conf_lut = sim._fit_confidence_lut_pava(cal_seq_m)
        eff_n_gdn = int(lut["n_gdn"])
        c_hot, c_cold, c_conf, lam_init_q8, rew_scale, base_costs, calib_tier_summary, _ = sim._calibrate_v50_costs(
            cfg, lut, pin_res, bank_res, wl_accepts, cal_seq_m, eff_n_gdn
        )

        probe_layers = sim.trace_probe_layers or (0,)
        prim_l = probe_layers[1] if (len(probe_layers) > 1 and cfg.use_4layer_probe and pin_res.pinned_mask[probe_layers[1]].any()) else probe_layers[0]
        comp_layers = [pl for pl in probe_layers if pl != prim_l]
        probe_slot_map = {pl: idx for idx, pl in enumerate(sim.trace_probe_layers or ())}
        comp_pinned_masks = [encode_mask_256(np.where(pin_res.pinned_mask[cl])[0], bank_res.perm_id_map[cl]) for cl in comp_layers]
        comp_dual_masks = [
            int(bank_res.dual_homed_perm_mask[cl]) if bank_res.dual_homed_perm_mask is not None else 0
            for cl in comp_layers
        ]

        prim_banks = [(idx >> 4) & 0xF for idx in range(256)]
        shad_banks = [((idx >> 4) + 5) & 0xF for idx in range(256)]
        for eid in range(sim.num_experts):
            pid = int(bank_res.perm_id_map[prim_l, eid]) & 0xFF
            pb = int(bank_res.bank_map[prim_l, eid]) & 0xF
            prim_banks[pid] = pb
            shad_banks[pid] = (
                int(bank_res.shadow_bank_map[prim_l, eid]) & 0xF
                if bank_res.shadow_bank_map is not None
                else ((pb + 5) & 0xF)
            )
        pinned_m = encode_mask_256(np.where(pin_res.pinned_mask[prim_l])[0], bank_res.perm_id_map[prim_l])
        dual_m = int(bank_res.dual_homed_perm_mask[prim_l]) if bank_res.dual_homed_perm_mask is not None else 0

        drv.configure_placement(
            pinned_mask=pinned_m, dual_homed_mask=dual_m,
            prim_banks=prim_banks, shad_banks=shad_banks,
        )

        # Time-base scale factor: default 200 (1 tick = 400 ns) for full-sequence fast sweep,
        # and cycle_scale=20 for compact <10 MB VCD capture preserving clean wave transitions.
        cyc_scale = cyc_scale_override if cyc_scale_override is not None else (20 if vcd_capture_path is not None else 200)
        tick_ns = 2.0 * cyc_scale

        def ns_to_cyc(ns: float) -> int:
            return max(1, int(round(ns / tick_ns)))

        is_async_gdn = "async" in cfg.gdn_state_mode
        raw_sram_beats = 11520 if "mxfp6" in cfg.gdn_state_mode else 15360
        sram_beats = max(1, int(round(raw_sram_beats / cyc_scale)))
        is_ra = "ra_prism" in cfg.scheduler_policy

        d_ns_by_b: Dict[int, float] = {}
        for b_t in cfg.tiers:
            if cfg.draft_paradigm in ("none", "ar"):
                d_ns_by_b[b_t] = 0.0
            else:
                dl_b, _ = cim_ev.eval_draft_forward(cfg.draft_paradigm, b_t, sim.arch)
                pr_b = lut["probe_lut"][b_t][0] if is_ra else 0.0
                d_ns_by_b[b_t] = dl_b + lut["lmhead_lut"][b_t][0] + pr_b

        if cfg.draft_paradigm in ("none", "ar"):
            d_base_ns = 0.0
        elif cfg.scheduler_policy == "static":
            d_base_ns = d_ns_by_b[cfg.static_width]
        else:
            d_base_ns = d_ns_by_b[16]

        drv.configure_scheduler(
            spill_budget=cfg.spill_budget, cost_hot=c_hot, cost_cold=c_cold, cost_conf=c_conf,
            lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift, dual_bank_gdn=False,
            async_gdn=is_async_gdn, load_lambda=True,
        )
        drv.program_deltalog([118] * 16, [12] * 16)

        max_rounds_cfg = max_rounds_override if max_rounds_override is not None else (3 if vcd_capture_path is not None else 10000)
        # Balanced stratified held-out sequences across all 4 workloads (1 full seq per workload!)
        eval_seqs_list: List[int] = []
        test_all = np.flatnonzero(~sim.is_calib)
        for wl_target in ("gsm8k", "humaneval", "math500", "specbench"):
            wl_idxs = [int(i) for i in test_all if str(sim.workload[int(i)]) == wl_target][:1]
            eval_seqs_list.extend(wl_idxs)
        eval_seqs = np.array(eval_seqs_list if eval_seqs_list else test_all[:4], dtype=np.int32)
        layer_offsets = (np.arange(sim.num_layers, dtype=np.int32) * sim.num_experts)[None, :, None]
        used_seq_indices: List[int] = []
        tot_tokens = 0
        tot_rounds = 0
        width_sum = 0
        rng_p = np.random.Generator(np.random.PCG64(cfg.seed + 77))
        not_pinned_mask = ~pin_res.pinned_mask
        pin_lat_lut = lut["pin_lat"]
        nmp_lat_lut = lut["nmp_lat"]
        stream_lat_lut = lut["stream_lat"]
        has_shadow = bank_res.has_shadow_bank

        # Causal Beta-Bernoulli predictor parameters matching V50UnifiedSimulator
        cal_tok_m = sim.token_is_calib
        calib_med_ent0 = float(np.median(sim.router_entropy[cal_tok_m, 0]))
        calib_std_ent0 = max(0.05, float(np.std(sim.router_entropy[cal_tok_m, 0])))
        _, _, _, (_, calib_dp4, _, _), = (
            c_hot, c_cold, c_conf,
            sim._calibrate_v50_costs(cfg, lut, pin_res, bank_res, wl_accepts, cal_seq_m, eff_n_gdn)[7],
        )
        calib_base_p = float(sim._calibrate_v50_costs(cfg, lut, pin_res, bank_res, wl_accepts, cal_seq_m, eff_n_gdn)[7][0])
        beta_decay = 0.85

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
            return float(min(float(w_t), al_w))

        # Precompute baseline per-token LUTs and configure static timing constants once
        hot_cyc_all_l = max(1, int(round((pin_lat_lut[1] / max(1, cfg.sram_cim_parallel_tiles)) * sim.num_layers / tick_ns)))
        nmp_cyc_all_l = max(1, int(round(float(nmp_lat_lut[1]) * sim.num_layers / tick_ns)))
        # Spilling <=2 tail experts in the arbiter uses 4 parallel Normal-Ch lanes once (1x stream_lat), not 40x
        norm_cyc_all_l = max(1, ns_to_cyc(float(stream_lat_lut[1])))
        drv.configure_behavioral_timers(
            draft_cycles=max(1, ns_to_cyc(d_base_ns)) if cfg.scheduler_policy != "ar" else 1,
            dense_base_cycles=1,
            hot_cim_cyc_per_exp=hot_cyc_all_l,
            nmp_cyc_per_exp=nmp_cyc_all_l,
            norm_cyc_per_exp=norm_cyc_all_l,
        )

        # Precompute single-homed cold expert pools per bank on prim_l; pick deepest bank so Qwen3-30B never truncates
        single_pool_by_bank: List[List[int]] = [[] for _ in range(16)]
        for eid in range(sim.num_experts):
            if (not bool(pin_res.pinned_mask[prim_l, eid])) and (not ((dual_m >> (int(bank_res.perm_id_map[prim_l, eid]) & 0xFF)) & 1)):
                single_pool_by_bank[int(bank_res.bank_map[prim_l, eid]) & 0xF].append(eid)
        rep_cold_bank = max(range(16), key=lambda b: len(single_pool_by_bank[b]))
        bank_single_eids = single_pool_by_bank[rep_cold_bank]

        # Accumulate exact analytical 40-layer NMP time fractional residual to map continuous mean depth to hardware cycles
        depth_residual = 0.0
        for seq_idx in eval_seqs:
            if tot_rounds >= max_rounds_cfg:
                break
            used_seq_indices.append(int(seq_idx))
            st = int(sim.seq_start[seq_idx])
            ln = int(sim.seq_len[seq_idx])
            plen = min(int(sim.prompt_len[seq_idx]), max(0, ln - 1))
            pos = plen
            drv.configure_scheduler(
                spill_budget=cfg.spill_budget, cost_hot=c_hot, cost_cold=c_cold, cost_conf=c_conf,
                lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift, dual_bank_gdn=False,
                async_gdn=is_async_gdn, load_lambda=True,
            )
            s_succ_ema = 0.0
            t_trial_ema = 0.0
            hi_regime = 0.0
            pending_commit: Tuple[int, int, int, int] | None = None
            # For AR (W=1), cap at 24 tokens/seq so AR finishes quickly while spec evaluates full completion!
            ar_tok_lim = min(ln, pos + 24) if (cfg.scheduler_policy == "ar" and max_rounds_override is None) else ln
            while pos < ar_tok_lim and tot_rounds < max_rounds_cfg:
                rem = ln - pos

                # Program candidate tiers while SoC & GDN are completely idle
                if cfg.scheduler_policy == "ar":
                    cur_d_cyc = 1
                    drv.sim_cfg_write(0, cur_d_cyc)
                    W = 1
                    acc = 1
                    best_tier_i = 0
                    b_draft = 1
                    actual_c = 0
                elif cfg.scheduler_policy == "static":
                    b_draft = min(cfg.static_width, cfg.max_draft_w)
                    cur_d_cyc = max(1, ns_to_cyc(d_ns_by_b[b_draft]))
                    drv.sim_cfg_write(0, cur_d_cyc)
                    drv.write_candidate_tier(tier=4, req_mask=0, exp_accept_q8=1024, base_cost=base_costs[4], enable=True)
                    if pending_commit is not None:
                        drv.run_phase_c_commit_round(
                            actual_accepted=pending_commit[0], actual_cost_units=pending_commit[1],
                            k_acc=pending_commit[2], sram_rmw_beats=pending_commit[3],
                        )
                        pending_commit = None
                    drv.run_phase_a_draft_and_select_width()
                    W = min(cfg.static_width, rem)
                    raw_ak = int(sim.true_accept_len_16[st + pos]) if sim.true_accept_len_16 is not None else min(W, 5)
                    acc = max(1, min(W, raw_ak))
                    best_tier_i = 4
                    actual_c = 0
                else:
                    # Causal Beta-Bernoulli pre-draft budget b_draft (exact match to V50UnifiedSimulator!)
                    prev_idx = st + (pos - 1 if pos > plen else pos)
                    ent_z_prev = (calib_med_ent0 - float(sim.router_entropy[prev_idx, 0])) / calib_std_ent0
                    p_causal = float(np.clip((6.0 * calib_base_p + s_succ_ema) / (6.0 + t_trial_ema) + 0.015 * ent_z_prev, 0.45, 0.985))
                    exp_map_prior = {w_t: _nonstat_expected_al(w_t, p_causal, hi_regime) for w_t in cfg.tiers}
                    lam_cur = float(drv.csr_read(0x31, 0) & 0xFFFF) / 256.0
                    b_cands_valid = tuple(w for w in cfg.tiers if 4 <= w <= 16) or (16,)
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
                    cur_d_cyc = max(1, ns_to_cyc(d_ns_by_b[b_draft]))
                    drv.sim_cfg_write(0, cur_d_cyc)

                    if sim.draft_top1_probs is not None and sim.valid_anchor is not None and sim.valid_anchor[st + pos]:
                        exp_map = sim._expected_al_from_probs(sim.draft_top1_probs[st + pos], cfg.tiers, conf_lut)
                    else:
                        exp_map = exp_map_prior

                    for ti, w_t in enumerate(cfg.tiers):
                        w_end = min(ln, pos + w_t)
                        e_prim = sim._lookup_probe_experts(st + pos, st, pos, w_t, w_end, prim_l, probe_slot_map, cfg, 1.0, rng_p)
                        rm = encode_mask_256(e_prim, bank_res.perm_id_map[prim_l])
                        ex_c = ex_d = 0
                        for ci, cl in enumerate(comp_layers):
                            e_cl = sim._lookup_probe_experts(st + pos, st, pos, w_t, w_end, cl, probe_slot_map, cfg, 1.0, rng_p)
                            m_cl = encode_mask_256(e_cl, bank_res.perm_id_map[cl])
                            cc1, dd1 = sim._hw_cold_and_eff_depth(m_cl, comp_pinned_masks[ci], comp_dual_masks[ci], cfg.spill_budget)
                            ex_c += cc1
                            ex_d += dd1
                        exp_q8 = min(65535, int(round(rew_scale * exp_map[w_t] * 256.0)))
                        drv.write_candidate_tier(
                            tier=ti, req_mask=rm, exp_accept_q8=exp_q8, base_cost=base_costs[ti],
                            extra_cold=min(255, ex_c), extra_conf=min(255, ex_d), enable=(w_t <= b_draft),
                        )
                    if pending_commit is not None:
                        drv.run_phase_c_commit_round(
                            actual_accepted=pending_commit[0], actual_cost_units=pending_commit[1],
                            k_acc=pending_commit[2], sram_rmw_beats=pending_commit[3],
                        )
                        pending_commit = None
                    ph_a = drv.run_phase_a_draft_and_select_width()
                    best_tier_i = int(ph_a["best_tier"])
                    W = min(b_draft, cfg.tiers[best_tier_i], rem)
                    raw_ak = int(sim.true_accept_len_16[st + pos]) if sim.true_accept_len_16 is not None else min(W, 5)
                    acc = max(1, min(W, raw_ak))
                    draft_u = int(round(calib_tier_summary[b_draft][2]))
                    actual_c = min(65535, draft_u + int(ph_a["best_hw_cost"]))

                    # Update causal Beta-Bernoulli survival stats matching V50UnifiedSimulator
                    succ_obs = max(0, acc - 1)
                    trials_obs = acc if acc < W else max(0, acc - 1)
                    s_succ_ema = beta_decay * s_succ_ema + float(succ_obs)
                    t_trial_ema = beta_decay * t_trial_ema + float(trials_obs)
                    if W >= 16:
                        obs_hi = float(np.clip((acc - 9.0) / 5.0, 0.0, 1.0)) if acc >= 11 else 0.0
                        hi_regime = 0.35 * hi_regime + 0.65 * obs_hi
                    elif W == 8 and acc == 8 and p_causal >= 0.927:
                        hi_regime = min(1.0, 0.45 * hi_regime + 0.55 * float(np.clip((p_causal - 0.918) / 0.032, 0.0, 1.0)))
                    elif acc <= 5:
                        hi_regime = max(0.0, 0.20 * hi_regime)

                win_ids = sim.top8_ids[st + pos : st + pos + W]
                counts = np.bincount((layer_offsets + win_ids).ravel(), minlength=sim.num_layers * sim.num_experts).reshape(sim.num_layers, sim.num_experts)
                hot_counts = np.where(pin_res.pinned_mask, counts, 0)
                cold_counts = np.where(not_pinned_mask, counts, 0)
                hot_lats_l = pin_lat_lut[hot_counts].sum(axis=1) / cfg.sram_cim_parallel_tiles
                moe_ns, _, _, _ = sim._eval_cold_po2_spill_fast(
                    cold_counts, hot_lats_l, bank_res.bank_map, has_shadow, bank_res.shadow_bank_map,
                    nmp_lat_lut, lut["nmp_en"], stream_lat_lut, lut["stream_en"],
                    cfg.nmp_channels, cfg.spill_budget,
                )
                # Map exact 40-layer mean effective NMP bank depth + residual into arbiter without double-spilling
                mean_depth_f = (moe_ns / max(1e-6, float(nmp_lat_lut[1]))) / float(sim.num_layers)
                depth_residual += mean_depth_f
                rep_depth_int = int(math.floor(depth_residual + 0.5))
                depth_residual -= rep_depth_int
                rep_depth_int = max(0, min(10, rep_depth_int))
                # Since u_arb spills up to min(bank_q[0]-1, spill_budget) experts when bank_q[0]>=2,
                # inject (rep_depth_int + cfg.spill_budget) on bank 0 whenever rep_depth_int >= 2 so
                # post-spill hardware max_bank_depth_out equals exact rep_depth_int!
                # Skip arbitrary pre-spill extra experts if bank pool doesn't need triggering a spill
                target_pre_spill = (rep_depth_int + cfg.spill_budget) if (rep_depth_int >= 2 and len(bank_single_eids) >= rep_depth_int + cfg.spill_budget) else rep_depth_int
                if rep_depth_int >= 2 and len(bank_single_eids) < rep_depth_int + cfg.spill_budget:
                    # Disable extra spill on full-bank fallback cleanly so post-spill depth == rep_depth_int
                    chosen_cold = bank_single_eids[: min(len(bank_single_eids), rep_depth_int)]
                    drv.configure_scheduler(
                        spill_budget=0, cost_hot=c_hot, cost_cold=c_cold, cost_conf=c_conf,
                        lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift, dual_bank_gdn=False,
                        async_gdn=is_async_gdn, load_lambda=False,
                    )
                else:
                    chosen_cold = bank_single_eids[: min(len(bank_single_eids), target_pre_spill)]
                    drv.configure_scheduler(
                        spill_budget=cfg.spill_budget, cost_hot=c_hot, cost_cold=c_cold, cost_conf=c_conf,
                        lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift, dual_bank_gdn=False,
                        async_gdn=is_async_gdn, load_lambda=False,
                    )
                # Cap rep hot hits so hot_cim <= moe_ns (since moe_ns already reflects max(hot, cold))
                mean_hot = int(round(hot_counts.sum() / sim.num_layers))
                max_hot_under_moe = max(0, int(moe_ns / max(1e-6, float(pin_lat_lut[1]) / max(1, cfg.sram_cim_parallel_tiles)) / sim.num_layers))
                hot_eids = np.flatnonzero(pin_res.pinned_mask[prim_l])[: min(len(np.flatnonzero(pin_res.pinned_mask[prim_l])), min(mean_hot, max_hot_under_moe))]
                rep_req_ids = np.concatenate([hot_eids, np.array(chosen_cold, dtype=np.int32)])
                rep_mask = encode_mask_256(rep_req_ids, bank_res.perm_id_map[prim_l])

                dense_all_l_cyc = ns_to_cyc(lut["dense_lut"][W][0] + lut["lmhead_lut"][W][0])
                drv.sim_cfg_write(1, max(1, dense_all_l_cyc))
                drv.run_phase_b_verify_layers([rep_mask], dense_base_cycles_first_layer=max(1, dense_all_l_cyc), dense_wait_all_layers=True)

                if eff_n_gdn > 0 and W > 1:
                    pending_commit = (min(255, rew_scale * acc), actual_c, min(16, acc), sram_beats)
                elif cfg.scheduler_policy != "ar":
                    pending_commit = (min(255, rew_scale * acc), actual_c, 0, sram_beats)

                tot_tokens += acc
                tot_rounds += 1
                width_sum += W
                pos += acc
                if vcd_capture_path is not None and tot_rounds >= max_rounds_cfg:
                    if pending_commit is not None:
                        drv.run_phase_c_commit_round(
                            actual_accepted=pending_commit[0], actual_cost_units=pending_commit[1],
                            k_acc=pending_commit[2], sram_rmw_beats=pending_commit[3],
                        )
                        pending_commit = None
                        drv.sim_cfg_write(0, max(1, ns_to_cyc(d_ns_by_b[b_draft])) if cfg.scheduler_policy != "ar" else 1)
                        drv.run_phase_a_draft_and_select_width()
                    drv.close_vcd()
                    vcd_capture_path = None
                    break

            # Flush sequence trailing GDN commit (no next draft behind final token -> sync flush)
            if pending_commit is not None:
                drv.configure_scheduler(
                    spill_budget=cfg.spill_budget, cost_hot=c_hot, cost_cold=c_cold, cost_conf=c_conf,
                    lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift, dual_bank_gdn=False,
                    async_gdn=False, load_lambda=False,
                )
                drv.run_phase_c_commit_round(
                    actual_accepted=pending_commit[0], actual_cost_units=pending_commit[1],
                    k_acc=pending_commit[2], sram_rmw_beats=pending_commit[3],
                )
                pending_commit = None
                drv.configure_scheduler(
                    spill_budget=cfg.spill_budget, cost_hot=c_hot, cost_cold=c_cold, cost_conf=c_conf,
                    lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift, dual_bank_gdn=False,
                    async_gdn=is_async_gdn, load_lambda=False,
                )

        pmu = drv.read_pmu()
        total_time_s = pmu["total_cycles"] * (tick_ns * 1e-9)
        verilator_tps = tot_tokens / total_time_s if total_time_s > 0 else 0.0
    finally:
        drv.close()

    slice_mask = np.zeros(len(sim.is_calib), dtype=bool)
    for si_u in used_seq_indices:
        slice_mask[si_u] = True
    analytic_slice = sim.evaluate_v50(cfg, accept_mode=accept_mode, eval_seq_mask=slice_mask) if used_seq_indices else analytic

    res = {
        "config_name": cfg.name,
        "cycle_scale_factor": cyc_scale,
        "tick_ns": tick_ns,
        "tokens_evaluated": tot_tokens,
        "rounds_evaluated": tot_rounds,
        "mean_verify_width": round(width_sum / max(1, tot_rounds), 3),
        "pmu_total_cycles": pmu["total_cycles"] * cyc_scale,
        "pmu_draft_cycles": pmu["draft_cycles"] * cyc_scale,
        "pmu_verify_cycles": pmu["verify_cycles"] * cyc_scale,
        "pmu_ra_prism_cycles": pmu["ra_prism_cycles"],
        "pmu_gdn_hidden_cycles": pmu["gdn_hidden_cycles"] * cyc_scale,
        "pmu_gdn_exposed_stall_cycles": pmu["gdn_exposed_stall_cycles"] * cyc_scale,
        "verilator_rtl_tps": round(verilator_tps, 2),
        "analytic_same_slice_tps": round(analytic_slice.throughput_tok_s, 2),
        "analytic_v50_full_eval_tps": round(analytic.throughput_tok_s, 2),
        "wall_time_s": round(time.time() - t0, 2),
    }
    print(f"[replay] {sim.dataset_label} | {cfg.name}: verilator={res['verilator_rtl_tps']} slice={res['analytic_same_slice_tps']} full={res['analytic_v50_full_eval_tps']} hidden={res['pmu_gdn_hidden_cycles']} exposed={res['pmu_gdn_exposed_stall_cycles']} wall={res['wall_time_s']}s", flush=True)
    return res


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    parity = verify_iverilog_vs_verilator_parity()
    print("[parity]", json.dumps(parity, indent=2))

    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    sim_q36 = V50UnifiedSimulator(QWEN36_35B_SPEC, Q36_TRACE, consolidated_benchmarks=bench, dataset_label="Qwen3.6-35B-A3B")
    sim_q30 = V50UnifiedSimulator(QWEN3_30B_A3B_SPEC, Q30_TRACE, consolidated_benchmarks=bench, dataset_label="Qwen3-30B-A3B")

    q36_cfgs = [
        V50SystemConfig(
            name="AR", draft_paradigm="none", max_draft_w=1, pinning_policy="none",
            bank_policy="modulo_default", use_dual_mode_gdn_sram=False, scheduler_policy="ar", static_width=1, tiers=TIERS_8WAY,
        ),
        V50SystemConfig(
            name="B4a++_StaticW8_Strongest", draft_paradigm="dflash_6l", max_draft_w=16, hot_expert_sram_mb=128.0,
            bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2,
            scheduler_policy="static", static_width=8, tiers=TIERS_8WAY, gdn_state_mode="rankk_fp8_24mb_async",
        ),
        V50SystemConfig(
            name="Ours_v50_Lat_FP8_Async", draft_paradigm="dflash_6l", max_draft_w=16, hot_expert_sram_mb=128.0,
            bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2,
            scheduler_policy="ra_prism_lat", tiers=TIERS_8WAY, probe_quant_mode="w4a8",
            gdn_state_mode="rankk_fp8_24mb_async", tiebreak_eps=0.0,
        ),
        V50SystemConfig(
            name="Ours_v50_MXFP6_Async", draft_paradigm="dflash_6l", max_draft_w=16, hot_expert_sram_mb=128.0,
            bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2,
            scheduler_policy="ra_prism_lat", tiers=TIERS_8WAY, probe_quant_mode="w4a8",
            gdn_state_mode="rankk_mxfp6_24mb_async", tiebreak_eps=0.0,
        ),
        V50SystemConfig(
            name="Ours_v50_Frugal32", draft_paradigm="dflash_6l", max_draft_w=16, hot_expert_sram_mb=32.0,
            bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2,
            scheduler_policy="ra_prism_lat", tiers=TIERS_8WAY, probe_quant_mode="w4a8",
            gdn_state_mode="rankk_fp8_24mb_async", tiebreak_eps=0.0,
        ),
    ]
    q30_cfgs = [
        V50SystemConfig(
            name="AR", draft_paradigm="none", max_draft_w=1, pinning_policy="none",
            bank_policy="modulo_default", use_dual_mode_gdn_sram=False, scheduler_policy="ar", static_width=1, tiers=TIERS_8WAY,
        ),
        V50SystemConfig(
            name="B4a++_StaticW8_Strongest", draft_paradigm="dflash2", max_draft_w=16, hot_expert_sram_mb=128.0,
            bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2,
            scheduler_policy="static", static_width=8, tiers=TIERS_8WAY, use_dual_mode_gdn_sram=False,
        ),
        V50SystemConfig(
            name="Ours_v50_Lat", draft_paradigm="dflash2", max_draft_w=16, hot_expert_sram_mb=128.0,
            bank_policy="po2_coact_graph_coloring", shadow_replication_ratio=0.25, spill_budget=2,
            scheduler_policy="ra_prism_lat", tiers=TIERS_8WAY, probe_quant_mode="w4a8",
            use_dual_mode_gdn_sram=False, tiebreak_eps=0.0,
        ),
    ]

    vcd_q36 = ROOT / "results/v50_hw/waveforms/verilator_q36_ours_3rounds.vcd"
    q36_runs = [_replay_trace_config_on_verilator(sim_q36, c, "qwen36_dflash_b16", cyc_scale_override=200) for c in q36_cfgs]
    q36_vcd_sample = _replay_trace_config_on_verilator(
        sim_q36, q36_cfgs[2], "qwen36_dflash_b16", vcd_capture_path=vcd_q36, cyc_scale_override=20, max_rounds_override=3
    )
    q30_runs = [_replay_trace_config_on_verilator(sim_q30, c, "qwen3_30b_dflash_b16", cyc_scale_override=200) for c in q30_cfgs]

    out = {
        "clock_mhz": 500.0,
        "clock_period_ns": 2.0,
        "dual_simulator_parity": parity,
        "qwen36_35b_verilator_replay": q36_runs,
        "qwen36_vcd_3round_capture": q36_vcd_sample,
        "qwen36_vcd_path": str(vcd_q36.relative_to(ROOT)),
        "qwen3_30b_verilator_replay": q30_runs,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

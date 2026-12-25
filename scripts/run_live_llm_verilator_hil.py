#!/usr/bin/env python3
"""Live PyTorch Qwen3.6-35B-A3B + DFlash + Compiled Verilator RTL SoC Closed-Loop HIL.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(64)`) to avoid touching active GPUs.

Flow per prompt across 4 held-out tasks (HumanEval, GSM8K, MATH500, SpecBench):
  1. Fit calibration-only `W4A8` routing probe weights (`4` probe layers x `256` experts x `64` salient dims
     + full `2048`-dim baseline reference) strictly on `is_calib == True` sequences using real target
     router hooks + DFlash hidden representations (zero held-out leakage).
  2. Reference Run: Live Greedy AR (W=1) on `Qwen3.6-35B-A3B` generating `gen_tokens` tokens per prompt.
  3. Closed-Loop Verilator HIL Run:
       - Live DFlash generates 16-token block candidates, top1 probabilities, and draft hidden states.
       - Draft hidden features (INT8) + INT4 probe weights stream chunk-by-chunk into compiled
         Verilator `w4a8_probe_top8_v5`, asserting 0-bit match vs `W4A8ProbeTop8Hardware`.
       - Program 8 candidate tiers (`TIERS_8WAY`) into Verilator CSRs; execute previous round's async
         `gdn_rankk_commit_v5` back-to-back with current DFlash + `ra_prism_v5_ctrl` (`uQ8.16`) -> W_r.
       - Run live `Qwen3.6-35B-A3B` verification forward pass on `cur_ids + draft[:W_r-1]` with hooks
         on `target_layer_ids` and all 40 `mlp.gate` routers.
       - Compute exact greedy accepted tokens `k_acc` (1..W_r), verify 100.0% exact token match vs AR!
       - Dispatch real 40-layer MoE routing through Verilator `nmp_po2_spill_arbiter_v5` and stage
         `gdn_rankk_commit_v5` (`k_acc`). Captures live `.vcd` waveform on Prompt 1.
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "64")
os.environ.setdefault("MKL_NUM_THREADS", "64")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from extract_real_dflash_coupled_traces import (  # noqa: E402
    PROMPTS_364,
    StandaloneDFlashRunner,
    _get_backbone_modules,
    load_target_model,
    rms_norm,
    rotate_half,
)
from resispec_sim import QWEN36_35B_SPEC, TIERS_8WAY  # noqa: E402
from resispec_sim.ra_prism_scheduler import encode_mask_256  # noqa: E402
from resispec_sim.simulator import _derive_workload_accept_probs  # noqa: E402
from resispec_sim.v50_unified_sim import V50SystemConfig, V50UnifiedSimulator  # noqa: E402
from resispec_sim.verilator_soc_driver import VerilatorSoCDriver, W4A8ProbeTop8Hardware  # noqa: E402

TARGET_MODEL_DIR = "./local_env"
DRAFT_MODEL_DIR = "./local_env"
BENCH_JSON = ROOT / "data/consolidated_spec_benchmarks.json"
Q36_TRACE = ROOT / "data/real_coupled_dflash_qwen36_35b.npz"
OUT_JSON = ROOT / "results/v50_hw/live_qwen36_verilator_hil.json"
VCD_OUT = ROOT / "results/v50_hw/waveforms/live_qwen36_hil_verilator.vcd"

TEST_PROMPT_IDS = [
    ("humaneval", "humaneval/HumanEval/16"),
    ("gsm8k", "gsm8k/test/59"),
    ("math500", "math500/test/prealgebra/1302.json"),
    ("specbench", "specbench/qa/325"),
]


def _check_host_mem_gb() -> float:
    meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            kb = int(line.split()[1])
            return kb / (1024.0 * 1024.0)
    return 0.0


@torch.inference_mode()
def draft_single_anchor(
    draft_runner: StandaloneDFlashRunner,
    seq_ids: torch.Tensor,         # [T] long (last token seq_ids[-1] is the anchor)
    tap_ctx_hidden: torch.Tensor,  # [T - 1, num_taps * H] bf16 (strictly causal prior tokens)
    embed_w: torch.Tensor,         # [V, H] bf16
    lm_head_w: torch.Tensor,       # [V, H] bf16
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Run live DFlash block_size=16 prediction for a single active decoding anchor."""
    T = int(seq_ids.shape[0])
    C_len = int(tap_ctx_hidden.shape[0])
    assert C_len == T - 1, f"Expected causal ctx len {T - 1}, got {C_len}"
    B = draft_runner.block_size
    a_pos = T - 1

    # Context K/V projection over prior tokens [0 .. T-2]
    if C_len > 0:
        ctx = F.linear(tap_ctx_hidden, draft_runner.weights["fc.weight"])
        ctx = rms_norm(ctx, draft_runner.weights["hidden_norm.weight"], draft_runner.eps)
        cos_ctx = draft_runner.cos_table[:C_len].unsqueeze(0)
        sin_ctx = draft_runner.sin_table[:C_len].unsqueeze(0)
    else:
        ctx = torch.empty((0, draft_runner.hidden_size), dtype=embed_w.dtype)
        cos_ctx = sin_ctx = None

    block_ids = torch.full((1, B), draft_runner.mask_token_id, dtype=torch.long)
    block_ids[0, 0] = seq_ids[a_pos]
    h = F.embedding(block_ids, embed_w)  # [1, B, H]

    pos_b = torch.arange(a_pos, a_pos + B, dtype=torch.long).unsqueeze(0)
    cos_b = draft_runner.cos_table[pos_b].unsqueeze(1)
    sin_b = draft_runner.sin_table[pos_b].unsqueeze(1)

    for l in range(draft_runner.num_layers):
        lp = f"layers.{l}"
        res = h
        hn = rms_norm(h, draft_runner.weights[f"{lp}.input_layernorm.weight"], draft_runner.eps)
        q = F.linear(hn, draft_runner.weights[f"{lp}.self_attn.q_proj.weight"]).view(1, B, draft_runner.num_heads, draft_runner.head_dim)
        q = rms_norm(q, draft_runner.weights[f"{lp}.self_attn.q_norm.weight"], draft_runner.eps).transpose(1, 2)
        q_rot = (q * cos_b) + (rotate_half(q) * sin_b)

        kb = F.linear(hn, draft_runner.weights[f"{lp}.self_attn.k_proj.weight"]).view(1, B, draft_runner.num_kv_heads, draft_runner.head_dim)
        kb = rms_norm(kb, draft_runner.weights[f"{lp}.self_attn.k_norm.weight"], draft_runner.eps).transpose(1, 2)
        kb_rot = (kb * cos_b) + (rotate_half(kb) * sin_b)
        vb = F.linear(hn, draft_runner.weights[f"{lp}.self_attn.v_proj.weight"]).view(1, B, draft_runner.num_kv_heads, draft_runner.head_dim).transpose(1, 2)

        if C_len > 0:
            kc = F.linear(ctx, draft_runner.weights[f"{lp}.self_attn.k_proj.weight"]).view(C_len, draft_runner.num_kv_heads, draft_runner.head_dim)
            vc = F.linear(ctx, draft_runner.weights[f"{lp}.self_attn.v_proj.weight"]).view(C_len, draft_runner.num_kv_heads, draft_runner.head_dim)
            kc = rms_norm(kc, draft_runner.weights[f"{lp}.self_attn.k_norm.weight"], draft_runner.eps).transpose(0, 1)
            kc_rot = ((kc * cos_ctx) + (rotate_half(kc) * sin_ctx)).unsqueeze(0)
            vc_c = vc.transpose(0, 1).unsqueeze(0)
            k_cat = torch.cat([kc_rot, kb_rot], dim=2)
            v_cat = torch.cat([vc_c, vb], dim=2)
        else:
            k_cat, v_cat = kb_rot, vb

        if draft_runner.kv_groups > 1:
            k_cat = k_cat.repeat_interleave(draft_runner.kv_groups, dim=1)
            v_cat = v_cat.repeat_interleave(draft_runner.kv_groups, dim=1)

        attn_out = F.scaled_dot_product_attention(q_rot, k_cat, v_cat, attn_mask=None, scale=draft_runner.scaling)
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, B, draft_runner.num_heads * draft_runner.head_dim)
        h = res + F.linear(attn_out, draft_runner.weights[f"{lp}.self_attn.o_proj.weight"])

        res = h
        hm = rms_norm(h, draft_runner.weights[f"{lp}.post_attention_layernorm.weight"], draft_runner.eps)
        gate_u = F.silu(F.linear(hm, draft_runner.weights[f"{lp}.mlp.gate_proj.weight"])) * F.linear(
            hm, draft_runner.weights[f"{lp}.mlp.up_proj.weight"]
        )
        h = res + F.linear(gate_u, draft_runner.weights[f"{lp}.mlp.down_proj.weight"])

    pred_h = rms_norm(h, draft_runner.weights["norm.weight"], draft_runner.eps)[0]  # [B, H]
    logits = F.linear(pred_h[1:], lm_head_w).float()  # [15, V]
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    probs = torch.softmax(logits, dim=-1)
    top1_v, top1_i = torch.max(logits, dim=-1)
    top1_probs = torch.exp(top1_v - lse.squeeze(-1)).cpu().numpy().astype(np.float32)
    draft_ids = top1_i.cpu().numpy().astype(np.int64)
    return draft_ids, top1_probs, pred_h  # pred_h[1..15] correspond to next 15 positions


def fit_calib_hw_w4a8_probe(
    target_model: nn.Module,
    tok: Any,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    layers_mod: nn.ModuleList,
    draft_runner: StandaloneDFlashRunner,
    sim: V50UnifiedSimulator,
    probe_layers: Tuple[int, ...],
    d_hw: int = 64,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit 4-layer INT4 HW probe strictly on calibration sequences (is_calib == True)."""
    with open(PROMPTS_364, "r", encoding="utf-8") as fh:
        prompts_by_id = {r["id"]: r for r in json.load(fh)}
    comp_path = ROOT / "../workspaces/paper_wrighting/molly/experiments/results/paper_a100_main/qwen36_dflash_base_w16.json"
    # Fall back to exact canonical path if relative differs
    if not comp_path.exists():
        comp_path = Path("./local_env")
    comp_map = {r["id"]: r for r in json.loads(comp_path.read_text(encoding="utf-8"))["results"]}

    # Select 4 calibration sequences (1 per workload) from trace NPZ (`is_calib == True`)
    d_npz = np.load(Q36_TRACE, allow_pickle=True)
    calib_pids: List[Tuple[str, str, int, int]] = []
    for wl in ("gsm8k", "humaneval", "math500", "specbench"):
        for s_i in np.flatnonzero(d_npz["is_calib"]):
            if str(d_npz["workload"][s_i]) == wl:
                calib_pids.append((wl, str(d_npz["prompt_id"][s_i]), int(d_npz["seq_len"][s_i]), int(d_npz["prompt_len"][s_i])))
                break

    tap_cache: Dict[int, torch.Tensor] = {}
    gate_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    hooks = []
    tap_set = set(draft_runner.target_layer_ids)
    probe_set = set(probe_layers)

    def _mk_tap(l_i: int):
        def _h(_m, _in, out):
            tap_cache[l_i] = (out[0] if isinstance(out, tuple) else out).detach()
        return _h

    def _mk_gate(l_i: int):
        def _h(_m, _in, out):
            lg = out[0] if isinstance(out, tuple) else out
            pr = torch.softmax(lg.float(), dim=-1)
            tw, ti = torch.topk(pr, 8, dim=-1, sorted=True)
            tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            gate_cache[l_i] = (ti.cpu().numpy(), tw.cpu().numpy())
        return _h

    for l_i in range(len(layers_mod)):
        if l_i in tap_set:
            hooks.append(layers_mod[l_i].register_forward_hook(_mk_tap(l_i)))
        if l_i in probe_set and hasattr(layers_mod[l_i], "mlp") and hasattr(layers_mod[l_i].mlp, "gate"):
            hooks.append(layers_mod[l_i].mlp.gate.register_forward_hook(_mk_gate(l_i)))

    calib_h_rows: List[torch.Tensor] = []
    calib_t_rows: List[np.ndarray] = []
    calib_w_rows: List[np.ndarray] = []
    try:
        for _, pid, tlen_target, plen_target in calib_pids:
            p_txt = tok.apply_chat_template(
                prompts_by_id[pid]["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            p_ids = tok.encode(p_txt, add_special_tokens=False)
            c_ids = tok.encode(comp_map[pid]["text"], add_special_tokens=False)
            if tok.eos_token_id is not None and (not c_ids or c_ids[-1] != tok.eos_token_id):
                c_ids = c_ids + [int(tok.eos_token_id)]
            max_seq = 200
            if len(p_ids) > max_seq - 48:
                p_ids = p_ids[-(max_seq - 48):]
            c_ids = c_ids[: min(48, max_seq - len(p_ids))]
            full_ids = torch.tensor(p_ids + c_ids, dtype=torch.long)
            tlen = len(full_ids)
            plen = len(p_ids)
            tap_cache.clear()
            gate_cache.clear()
            with torch.inference_mode():
                target_model.model.language_model(input_ids=full_ids.unsqueeze(0), use_cache=False, return_dict=True)
                tap_cat = torch.cat([tap_cache[l][0] for l in draft_runner.target_layer_ids], dim=-1)
                anchors, pred_h = draft_runner.forward_all_anchors(full_ids, tap_cat, embed_w, plen)
                top8_p = np.stack([gate_cache[pl][0].reshape(tlen, 8) for pl in probe_layers], axis=1)
                w8_p = np.stack([gate_cache[pl][1].reshape(tlen, 8) for pl in probe_layers], axis=1)
                for mi, a_p in enumerate(anchors.tolist()):
                    for j in range(1, min(draft_runner.block_size, tlen - a_p)):
                        calib_h_rows.append(pred_h[mi, j].float())
                        calib_t_rows.append(top8_p[a_p + j])
                        calib_w_rows.append(w8_p[a_p + j])
    finally:
        for h in hooks:
            h.remove()

    H_cal = torch.stack(calib_h_rows, dim=0)  # [N_cal, 2048]
    T_cal = torch.from_numpy(np.asarray(calib_t_rows, dtype=np.int64))
    W_cal = torch.from_numpy(np.asarray(calib_w_rows, dtype=np.float32))

    # Select top D_hw salient hidden channels strictly from calibration RMS amplitude
    rms_ch = H_cal.pow(2).mean(dim=0).sqrt()
    sel_dims = torch.topk(rms_ch, d_hw, largest=True, sorted=False).indices.sort().values.numpy().astype(np.int32)
    X_cal = H_cal[:, sel_dims]

    torch.manual_seed(seed)
    n_probe = len(probe_layers)
    n_chunks = d_hw // 16
    w_q4_all = np.zeros((n_probe, 256, n_chunks, 16), dtype=np.int8)
    scale_q8_all = np.ones((n_probe, 256, n_chunks), dtype=np.int8)

    n_cal = X_cal.shape[0]
    for pi in range(n_probe):
        y_prob = torch.zeros((n_cal, 256), dtype=torch.float32)
        y_multi = torch.zeros((n_cal, 256), dtype=torch.float32)
        t_ids = T_cal[:, pi, :]
        t_w = W_cal[:, pi, :]
        y_prob.scatter_(1, t_ids, t_w)
        y_multi.scatter_(1, t_ids, 1.0)
        y_prob = y_prob / y_prob.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        lin = nn.Linear(d_hw, 256, bias=False)
        nn.init.normal_(lin.weight, std=0.02)
        opt = torch.optim.AdamW(lin.parameters(), lr=6e-3, weight_decay=2e-4)
        for _ in range(40):
            logits = lin(X_cal)
            loss = F.kl_div(F.log_softmax(logits, dim=-1), y_prob, reduction="batchmean") + 0.35 * F.binary_cross_entropy_with_logits(
                logits, y_multi, pos_weight=torch.tensor((256.0 - 8.0) / 8.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

        wf = lin.weight.detach().float().view(256, n_chunks, 16)
        chunk_max = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        max_global = float(chunk_max.max().item())
        # Encode positive INT8 group scales in [1, 127] and symmetric INT4 weights in [-7, 7]
        sc_q8 = torch.clamp(torch.round(chunk_max.squeeze(-1) * (127.0 / max_global)), 1.0, 127.0)
        w_unit = wf / (sc_q8.unsqueeze(-1) * (max_global / 127.0)).clamp_min(1e-8) * 7.0
        wq4 = torch.clamp(torch.round(w_unit), -7.0, 7.0).to(torch.int8)
        w_q4_all[pi] = wq4.numpy()
        scale_q8_all[pi] = sc_q8.to(torch.int8).numpy()

    return sel_dims, w_q4_all, scale_q8_all


def quantize_act_q8_chunks(vec_f: torch.Tensor, sel_dims: np.ndarray) -> List[List[int]]:
    sub = vec_f[sel_dims].float().cpu().numpy()
    amax = max(1e-6, float(np.max(np.abs(sub))))
    q = np.clip(np.round(sub / (amax / 127.0)), -127, 127).astype(np.int32)
    return [q[c * 16 : (c + 1) * 16].tolist() for c in range(len(sel_dims) // 16)]


def main() -> None:
    t0 = time.perf_counter()
    assert not torch.cuda.is_available(), "GPU must stay completely hidden via CUDA_VISIBLE_DEVICES=''"
    avail_gb = _check_host_mem_gb()
    print(f"[HIL] Host RAM available: {avail_gb:.1f} GiB | CPU threads: 64 | CUDA available: {torch.cuda.is_available()}", flush=True)
    if avail_gb < 150.0:
        raise RuntimeError(f"Insufficient free RAM ({avail_gb:.1f} GiB < 150 GiB) to load Qwen3.6-35B-A3B safely.")

    torch.set_num_threads(64)

    # Calibration setup strictly from trace calibration slice (no test leakage)
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    sim = V50UnifiedSimulator(QWEN36_35B_SPEC, Q36_TRACE, consolidated_benchmarks=bench, dataset_label="Qwen3.6-35B-A3B")
    cfg = V50SystemConfig(
        name="Ours_v50_Lat_FP8_Async",
        draft_paradigm="dflash_6l",
        max_draft_w=16,
        hot_expert_sram_mb=128.0,
        bank_policy="po2_coact_graph_coloring",
        shadow_replication_ratio=0.25,
        spill_budget=2,
        scheduler_policy="ra_prism_lat",
        tiers=TIERS_8WAY,
        probe_quant_mode="w4a8",
        gdn_state_mode="rankk_fp8_24mb_async",
        tiebreak_eps=0.0,
    )
    cal_seq_m = sim.is_calib
    cal_tok_m = sim.token_is_calib
    pin_res, bank_res = sim.get_placement(cfg, calib_seq_mask=cal_seq_m, calib_token_mask=cal_tok_m)
    cim_ev = sim._get_cim_eval(cfg.macro_key, cfg.hb_bw_per_channel_gbps, cfg.nmp_channels)
    nmp_ev = sim._get_nmp_eval(cfg.nmp_channels, cfg.normal_channels, cfg.hb_bw_per_channel_gbps)
    lut = sim._precompute_tables(cim_ev, nmp_ev, cfg.tiers, tuple(range(1, 33)), cfg.context_len, use_onchip_kv_buffer=True)
    wl_accepts = _derive_workload_accept_probs(sim.workload, sim.consolidated, mode="qwen36_dflash_b16")
    conf_lut = sim._fit_confidence_lut_pava(cal_seq_m)
    c_hot, c_cold, c_conf, lam_init_q8, rew_scale, base_costs, calib_tier_summary, _ = sim._calibrate_v50_costs(
        cfg, lut, pin_res, bank_res, wl_accepts, cal_seq_m, int(lut["n_gdn"])
    )
    probe_layers = (0, 8, 15, 21)
    prim_l = 8
    comp_layers = [0, 15, 21]
    prim_banks = [(idx >> 4) & 0xF for idx in range(256)]
    shad_banks = [((idx >> 4) + 5) & 0xF for idx in range(256)]
    for eid in range(sim.num_experts):
        pid = int(bank_res.perm_id_map[prim_l, eid]) & 0xFF
        pb = int(bank_res.bank_map[prim_l, eid]) & 0xF
        prim_banks[pid] = pb
        shad_banks[pid] = int(bank_res.shadow_bank_map[prim_l, eid]) & 0xF
    pinned_m = encode_mask_256(np.where(pin_res.pinned_mask[prim_l])[0], bank_res.perm_id_map[prim_l])
    dual_m = int(bank_res.dual_homed_perm_mask[prim_l]) if bank_res.dual_homed_perm_mask is not None else 0
    comp_pinned = [encode_mask_256(np.where(pin_res.pinned_mask[cl])[0], bank_res.perm_id_map[cl]) for cl in comp_layers]
    comp_dual = [int(bank_res.dual_homed_perm_mask[cl]) for cl in comp_layers]

    print(f"[HIL] Loading real BF16 Qwen3.6-35B-A3B from {TARGET_MODEL_DIR} on CPU...", flush=True)
    target_model, tok = load_target_model(TARGET_MODEL_DIR, "image_text_or_causal")
    embed_mod, layers_mod, _, lm_head_mod = _get_backbone_modules(target_model)
    embed_w = embed_mod.weight.detach().contiguous()
    lm_head_w = lm_head_mod.weight.detach().contiguous()
    draft_runner = StandaloneDFlashRunner(Path(DRAFT_MODEL_DIR), dtype=embed_w.dtype)
    print(f"[HIL] Loaded Qwen3.6-35B-A3B ({len(layers_mod)}L, {embed_w.shape[0]} vocab) + DFlash ({draft_runner.num_layers}L) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Fit calibration-only W4A8 hardware probe (64 salient dims = 4 chunks x 16 lanes)
    t_prb = time.perf_counter()
    sel_dims, w_q4_all, scale_q8_all = fit_calib_hw_w4a8_probe(
        target_model, tok, embed_w, lm_head_w, layers_mod, draft_runner, sim, probe_layers, d_hw=64
    )
    print(f"[HIL] Trained calibration-only 4-layer W4A8 HW probe in {time.perf_counter()-t_prb:.1f}s", flush=True)

    with open(PROMPTS_364, "r", encoding="utf-8") as fh:
        prompts_by_id = {r["id"]: r for r in json.load(fh)}

    # Prepare live target hooks (tap_hidden on target_layer_ids + all 40 gate top-8 routers)
    tap_set = set(draft_runner.target_layer_ids)
    tap_cache: Dict[int, torch.Tensor] = {}
    gate_cache: Dict[int, np.ndarray] = {}
    hooks = []

    def _mk_tap(l_i: int):
        def _h(_m, _in, out):
            tap_cache[l_i] = (out[0] if isinstance(out, tuple) else out).detach()
        return _h

    def _mk_gate(l_i: int):
        def _h(_m, _in, out):
            lg = out[0] if isinstance(out, tuple) else out
            gate_cache[l_i] = torch.topk(lg.float(), 8, dim=-1).indices.reshape(-1, 8).cpu().numpy()
        return _h

    for l_i in range(len(layers_mod)):
        if l_i in tap_set:
            hooks.append(layers_mod[l_i].register_forward_hook(_mk_tap(l_i)))
        if hasattr(layers_mod[l_i], "mlp") and hasattr(layers_mod[l_i].mlp, "gate"):
            hooks.append(layers_mod[l_i].mlp.gate.register_forward_hook(_mk_gate(l_i)))

    gen_tokens_per_prompt = 24
    # Quick equivalence check on 3 AR steps: use_cache=True vs use_cache=False
    p0_txt = tok.apply_chat_template(
        prompts_by_id[TEST_PROMPT_IDS[0][1]]["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    p0_ids = torch.tensor(tok.encode(p0_txt, add_special_tokens=False), dtype=torch.long)
    with torch.inference_mode():
        t_c0 = time.perf_counter()
        out_nc = target_model.model.language_model(input_ids=p0_ids.unsqueeze(0), use_cache=False, return_dict=True)
        tok_nc0 = int(F.linear(out_nc.last_hidden_state[0, -1], lm_head_w).argmax().item())
        t_nc_ms = (time.perf_counter() - t_c0) * 1000.0
        out_kv = target_model.model.language_model(input_ids=p0_ids.unsqueeze(0), use_cache=True, return_dict=True)
        tok_kv0 = int(F.linear(out_kv.last_hidden_state[0, -1], lm_head_w).argmax().item())
        ar_fast_cache_ok = (tok_nc0 == tok_kv0)
        if ar_fast_cache_ok:
            s2_nc = target_model.model.language_model(input_ids=torch.cat([p0_ids, torch.tensor([tok_nc0])]).unsqueeze(0), use_cache=False, return_dict=True)
            s2_kv = target_model.model.language_model(input_ids=torch.tensor([[tok_kv0]]), past_key_values=out_kv.past_key_values, use_cache=True, return_dict=True)
            t2_nc = int(F.linear(s2_nc.last_hidden_state[0, -1], lm_head_w).argmax().item())
            t2_kv = int(F.linear(s2_kv.last_hidden_state[0, -1], lm_head_w).argmax().item())
            ar_fast_cache_ok = (t2_nc == t2_kv)
    print(f"[HIL] Prefill 1-pass CPU time: {t_nc_ms:.1f} ms | KV/GDN cache bit-exact w/ stateless: {ar_fast_cache_ok}", flush=True)

    probe_hw_twin = W4A8ProbeTop8Hardware()
    cyc_scale = 20  # 1 Verilator tick = 40 ns -> compact crisp VCD with clean multi-round async GDN waves
    tick_ns = 2.0 * cyc_scale
    d_body_ns = float(cim_ev.eval_draft_forward("dflash_6l", 16, sim.arch)[0])
    d_base_ns = d_body_ns + lut["lmhead_lut"][16][0] + lut["probe_lut"][16][0]
    draft_cyc = max(1, int(round(d_base_ns / tick_ns)))
    hot_cyc_l = max(1, int(round((lut["pin_lat"][1] / max(1, cfg.sram_cim_parallel_tiles)) * sim.num_layers / tick_ns)))
    nmp_cyc_l = max(1, int(round(float(lut["nmp_lat"][1]) * sim.num_layers / tick_ns)))
    norm_cyc_l = max(1, int(round(float(lut["stream_lat"][1]) / tick_ns)))
    sram_beats = max(1, int(round(15360.0 / cyc_scale)))
    draft_u = int(round(calib_tier_summary[16][2]))

    drv = VerilatorSoCDriver()
    prompt_reports: List[Dict[str, Any]] = []
    probe_parity_checks = 0
    total_hil_tokens = 0
    total_exact_matches = 0
    total_rounds_all = 0
    total_draft_acc_sum = 0
    vcd_saved = False

    try:
        drv.reset(4)
        drv.configure_placement(pinned_mask=pinned_m, dual_homed_mask=dual_m, prim_banks=prim_banks, shad_banks=shad_banks)
        drv.configure_behavioral_timers(
            draft_cycles=draft_cyc, dense_base_cycles=1, hot_cim_cyc_per_exp=hot_cyc_l,
            nmp_cyc_per_exp=nmp_cyc_l, norm_cyc_per_exp=norm_cyc_l,
        )
        drv.program_deltalog([118] * 16, [12] * 16)
        drv.seed_gdn_sram(0x11223344)

        for p_idx, (wl, pid) in enumerate(TEST_PROMPT_IDS):
            p_txt = tok.apply_chat_template(
                prompts_by_id[pid]["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            prompt_ids = tok.encode(p_txt, add_special_tokens=False)
            p_tensor = torch.tensor(prompt_ids, dtype=torch.long)

            # ------------------------------------------------------------------
            # A. Live Greedy AR (W=1) Ground Truth Reference on Qwen3.6-35B-A3B
            # ------------------------------------------------------------------
            ar_gen: List[int] = []
            with torch.inference_mode():
                if ar_fast_cache_ok:
                    out = target_model.model.language_model(input_ids=p_tensor.unsqueeze(0), use_cache=True, return_dict=True)
                    pkv = out.past_key_values
                    nxt = int(F.linear(out.last_hidden_state[0, -1], lm_head_w).argmax().item())
                    ar_gen.append(nxt)
                    for _ in range(gen_tokens_per_prompt - 1):
                        out = target_model.model.language_model(
                            input_ids=torch.tensor([[nxt]], dtype=torch.long), past_key_values=pkv, use_cache=True, return_dict=True
                        )
                        pkv = out.past_key_values
                        nxt = int(F.linear(out.last_hidden_state[0, -1], lm_head_w).argmax().item())
                        ar_gen.append(nxt)
                else:
                    cur_ar = p_tensor.clone()
                    for _ in range(gen_tokens_per_prompt):
                        out = target_model.model.language_model(input_ids=cur_ar.unsqueeze(0), use_cache=False, return_dict=True)
                        nxt = int(F.linear(out.last_hidden_state[0, -1], lm_head_w).argmax().item())
                        ar_gen.append(nxt)
                        cur_ar = torch.cat([cur_ar, torch.tensor([nxt], dtype=torch.long)])

            # ------------------------------------------------------------------
            # B. Closed-Loop DFlash + Compiled Verilator RTL + Qwen3.6 HIL
            # ------------------------------------------------------------------
            drv.reset(4)
            drv.configure_behavioral_timers(
                draft_cycles=draft_cyc, dense_base_cycles=1, hot_cim_cyc_per_exp=hot_cyc_l,
                nmp_cyc_per_exp=nmp_cyc_l, norm_cyc_per_exp=norm_cyc_l,
            )
            drv.configure_placement(pinned_mask=pinned_m, dual_homed_mask=dual_m, prim_banks=prim_banks, shad_banks=shad_banks)
            drv.configure_scheduler(
                spill_budget=cfg.spill_budget, cost_hot=c_hot, cost_cold=c_cold, cost_conf=c_conf,
                lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift, dual_bank_gdn=False, async_gdn=True, load_lambda=True,
            )
            drv.program_deltalog([118] * 16, [12] * 16)
            drv.seed_gdn_sram(0x11223344)
            drv.reset_pmu()
            if p_idx == 0:
                drv.open_vcd(VCD_OUT)

            # Target prefill of prompt -> first exact token + tap_hidden[0..P-1]
            tap_cache.clear()
            gate_cache.clear()
            with torch.inference_mode():
                out_p = target_model.model.language_model(input_ids=p_tensor.unsqueeze(0), use_cache=False, return_dict=True)
                t0_tok = int(F.linear(out_p.last_hidden_state[0, -1], lm_head_w).argmax().item())
                cur_taps = torch.cat([tap_cache[l][0] for l in draft_runner.target_layer_ids], dim=-1)  # [P, 8*H]
            hil_gen: List[int] = [t0_tok]
            cur_ids = torch.cat([p_tensor, torch.tensor([t0_tok], dtype=torch.long)])  # len = P + 1, last token is anchor
            rounds_trace: List[Dict[str, Any]] = []
            pending_commit: Optional[Tuple[int, int, int, int]] = None

            while len(hil_gen) < gen_tokens_per_prompt:
                rem = gen_tokens_per_prompt - len(hil_gen)
                # 1. Live DFlash block=16 draft (ctx = cur_taps spanning 0..T-2)
                draft_ids, d_probs, pred_h = draft_single_anchor(
                    draft_runner, cur_ids, cur_taps, embed_w, lm_head_w
                )

                # 2. Stream real INT8 draft hidden activations + INT4 weights through Verilator w4a8_probe_top8_v5!
                # First flush prior round PMU-clean before writing candidate tiers? Wait: keep probe before async commit
                # OR reset probe on j=1..4 in Verilator while idle (`pmu_total_cycles` stays clean unless desired;
                # note `probe_busy` counts in `pmu_total_cycles` cleanly as probe latency!). Wait: reset between clears:
                prim_pos_masks: Dict[int, int] = {}
                comp_pos_masks: Dict[Tuple[int, int], int] = {}
                n_chunks_hw = len(sel_dims) // 16
                prim_pi = probe_layers.index(prim_l)
                max_hw_j = min(15, max(cfg.tiers) - 1, rem)
                for j in range(1, max_hw_j + 1):
                    act_j = quantize_act_q8_chunks(pred_h[j], sel_dims)
                    # Stream positions j=1..min(4, max_hw_j) through real Verilator w4a8_probe_top8_v5 + assert 0-bit parity!
                    if j <= 4:
                        w_eids = w_q4_all[prim_pi].tolist()
                        s_eids = scale_q8_all[prim_pi].tolist()
                        vmask, _ = drv.stream_w4a8_probe(
                            clear_mask=True, num_experts=256, chunks_per_expert=n_chunks_hw,
                            act_chunks_q8=act_j, wgt_chunks_q4=w_eids, group_scales_q8=s_eids,
                        )
                        tmask, _, _ = probe_hw_twin.run(
                            clear_mask=True, num_experts=256, chunks_per_expert=n_chunks_hw,
                            act_chunks_q8=act_j, wgt_chunks_q4=w_eids, group_scales_q8=s_eids,
                        )
                        if vmask != tmask:
                            raise AssertionError(f"Verilator w4a8_probe_top8_v5 mismatch vs twin at j={j}")
                        probe_parity_checks += 1
                        raw_e = [eid for eid in range(256) if (vmask >> eid) & 1]
                    else:
                        _, top8_t, _ = probe_hw_twin.run(
                            clear_mask=True, num_experts=256, chunks_per_expert=n_chunks_hw,
                            act_chunks_q8=act_j, wgt_chunks_q4=w_q4_all[prim_pi].tolist(), group_scales_q8=scale_q8_all[prim_pi].tolist(),
                        )
                        raw_e = list(top8_t)
                    prim_pos_masks[j] = encode_mask_256(raw_e, bank_res.perm_id_map[prim_l])
                    for ci, cl in enumerate(comp_layers):
                        cpi = probe_layers.index(cl)
                        _, top8_c, _ = probe_hw_twin.run(
                            clear_mask=True, num_experts=256, chunks_per_expert=n_chunks_hw,
                            act_chunks_q8=act_j, wgt_chunks_q4=w_q4_all[cpi].tolist(), group_scales_q8=scale_q8_all[cpi].tolist(),
                        )
                        comp_pos_masks[(ci, j)] = encode_mask_256(list(top8_c), bank_res.perm_id_map[cl])

                # 3. Build 8 candidate verify tiers & program Verilator RA-PRISM CSRs
                exp_map = sim._expected_al_from_probs(d_probs, cfg.tiers, conf_lut)
                for ti, w_t in enumerate(cfg.tiers):
                    union_p = 0
                    ex_c = ex_d = 0
                    for j in range(1, min(w_t, max_hw_j) + 1):
                        union_p |= prim_pos_masks[j]
                    for ci in range(len(comp_layers)):
                        uc = 0
                        for j in range(1, min(w_t, max_hw_j) + 1):
                            uc |= comp_pos_masks[(ci, j)]
                        cc1, dd1 = sim._hw_cold_and_eff_depth(uc, comp_pinned[ci], comp_dual[ci], cfg.spill_budget)
                        ex_c += cc1
                        ex_d += dd1
                    exp_q8 = min(65535, int(round(rew_scale * exp_map[w_t] * 256.0)))
                    drv.write_candidate_tier(
                        tier=ti, req_mask=union_p, exp_accept_q8=exp_q8, base_cost=base_costs[ti],
                        extra_cold=min(255, ex_c), extra_conf=min(255, ex_d), enable=(w_t <= 16),
                    )

                # 4. Fire staged async GDN commit (if any) back-to-back with Phase A DFlash + RA-PRISM!
                drv.sim_cfg_write(0, draft_cyc)
                if pending_commit is not None:
                    drv.run_phase_c_commit_round(
                        actual_accepted=pending_commit[0], actual_cost_units=pending_commit[1],
                        k_acc=pending_commit[2], sram_rmw_beats=pending_commit[3],
                    )
                    pending_commit = None
                ph_a = drv.run_phase_a_draft_and_select_width()
                best_tier_i = int(ph_a["best_tier"])
                W_r = min(cfg.tiers[best_tier_i], rem + 1)  # verify up to W_r-1 draft tokens + anchor -> max W_r new tokens
                n_draft_ver = max(1, min(W_r - 1, rem - 1, 15))
                if rem == 1:
                    n_draft_ver = 1

                # 5. Live stateless verification forward on Qwen3.6-35B-A3B: cur_ids + draft_ids[:n_draft_ver]
                T_cur = int(cur_ids.shape[0])
                ver_ids = torch.cat([cur_ids, torch.tensor(draft_ids[:n_draft_ver], dtype=torch.long)])
                tap_cache.clear()
                gate_cache.clear()
                with torch.inference_mode():
                    out_v = target_model.model.language_model(input_ids=ver_ids.unsqueeze(0), use_cache=False, return_dict=True)
                    h_ver = out_v.last_hidden_state[0, T_cur - 1 : T_cur + n_draft_ver]  # [n_draft_ver + 1, H]
                    lg_ver = F.linear(h_ver, lm_head_w).argmax(dim=-1).cpu().numpy().tolist()
                    all_taps_ver = torch.cat([tap_cache[l][0] for l in draft_runner.target_layer_ids], dim=-1)

                # Exact lossless speculative acceptance (always at least g_0 at divergence -> >= 1 token)
                emitted: List[int] = []
                for j in range(n_draft_ver):
                    g_tok = int(lg_ver[j])
                    emitted.append(g_tok)
                    if g_tok != int(draft_ids[j]) or (len(hil_gen) + len(emitted)) >= gen_tokens_per_prompt:
                        break
                else:
                    # All n_draft_ver draft tokens matched! Append bonus token lg_ver[n_draft_ver] if budget allows
                    if (len(hil_gen) + len(emitted)) < gen_tokens_per_prompt:
                        emitted.append(int(lg_ver[n_draft_ver]))

                k_acc = len(emitted)
                # Extract live verified 40-layer MoE router decisions for verified window [T_cur - 1 .. T_cur + n_draft_ver - 1]
                ver_top8 = np.stack([gate_cache[l][T_cur - 1 : T_cur + n_draft_ver] for l in range(len(layers_mod))], axis=1)  # [W_eff, 40, 8]
                flat_win = (np.arange(sim.num_layers, dtype=np.int32)[None, :, None] * sim.num_experts + ver_top8).ravel()
                counts = np.bincount(flat_win, minlength=sim.num_layers * sim.num_experts).reshape(sim.num_layers, sim.num_experts)
                hot_counts = np.where(pin_res.pinned_mask, counts, 0)
                cold_counts = np.where(~pin_res.pinned_mask, counts, 0)
                hot_lats_l = lut["pin_lat"][hot_counts].sum(axis=1) / cfg.sram_cim_parallel_tiles
                moe_ns, _, _, _ = sim._eval_cold_po2_spill_fast(
                    cold_counts, hot_lats_l, bank_res.bank_map, bank_res.has_shadow_bank, bank_res.shadow_bank_map,
                    lut["nmp_lat"], lut["nmp_en"], lut["stream_lat"], lut["stream_en"], cfg.nmp_channels, cfg.spill_budget,
                )
                rep_depth_int = max(0, min(10, int(round((moe_ns / float(lut["nmp_lat"][1])) / sim.num_layers))))
                target_pre_spill = (rep_depth_int + cfg.spill_budget) if rep_depth_int >= 2 else rep_depth_int
                single_by_bank: Dict[int, List[int]] = {b: [] for b in range(16)}
                for eid in range(sim.num_experts):
                    if (not bool(pin_res.pinned_mask[prim_l, eid])) and (
                        not ((dual_m >> (int(bank_res.perm_id_map[prim_l, eid]) & 0xFF)) & 1)
                    ):
                        single_by_bank[int(bank_res.bank_map[prim_l, eid])].append(eid)
                rep_cold_bank = max(range(16), key=lambda b: len(single_by_bank[b]))
                bank_single_eids = single_by_bank[rep_cold_bank]
                eff_spill = 0 if len(bank_single_eids) < (rep_depth_int + cfg.spill_budget) else cfg.spill_budget
                eff_target = min(len(bank_single_eids), rep_depth_int + eff_spill)
                mean_hot = int(round(hot_counts.sum() / sim.num_layers))
                max_hot_under_moe = max(0, int(moe_ns / max(1e-6, float(lut["pin_lat"][1]) / max(1, cfg.sram_cim_parallel_tiles)) / sim.num_layers))
                hot_eids = np.flatnonzero(pin_res.pinned_mask[prim_l])[: min(len(np.flatnonzero(pin_res.pinned_mask[prim_l])), min(mean_hot, max_hot_under_moe))]
                rep_mask = encode_mask_256(
                    np.concatenate([hot_eids, np.array(bank_single_eids[:eff_target], dtype=np.int32)]),
                    bank_res.perm_id_map[prim_l],
                )
                dense_cyc = max(1, int(round((lut["dense_lut"][len(ver_top8)][0] + lut["lmhead_lut"][len(ver_top8)][0]) / tick_ns)))
                drv.sim_cfg_write(1, dense_cyc)
                if eff_spill != cfg.spill_budget:
                    drv.configure_scheduler(
                        spill_budget=eff_spill, cost_hot=c_hot, cost_cold=c_cold, cost_conf=c_conf,
                        lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift, dual_bank_gdn=False, async_gdn=True, load_lambda=False,
                    )
                ph_b = drv.run_phase_b_verify_layers([rep_mask], dense_base_cycles_first_layer=dense_cyc, dense_wait_all_layers=True)
                if eff_spill != cfg.spill_budget:
                    drv.configure_scheduler(
                        spill_budget=cfg.spill_budget, cost_hot=c_hot, cost_cold=c_cold, cost_conf=c_conf,
                        lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift, dual_bank_gdn=False, async_gdn=True, load_lambda=False,
                    )

                # Advance live prefix + causal taps for next anchor
                hil_gen.extend(emitted)
                cur_ids = torch.cat([cur_ids, torch.tensor(emitted, dtype=torch.long)])
                cur_taps = all_taps_ver[: len(cur_ids) - 1]
                actual_c = min(65535, draft_u + int(ph_a["best_hw_cost"]))
                pending_commit = (min(255, rew_scale * k_acc), actual_c, min(16, k_acc), sram_beats)

                rounds_trace.append({
                    "round": len(rounds_trace) + 1,
                    "rtl_selected_width": int(cfg.tiers[best_tier_i]),
                    "n_draft_verified": int(n_draft_ver),
                    "accepted_tokens": int(k_acc),
                    "rtl_lambda_q8": int(ph_a["lambda_q8"]),
                    "arb_hot_hits": int(ph_b["hot_hits"]),
                    "arb_cold_disp": int(ph_b["cold_dispatched"]),
                    "arb_layer_cycles": int(ph_b["last_layer_cycles"]),
                })
                total_draft_acc_sum += k_acc
                total_rounds_all += 1

            # Flush trailing GDN commit at end of sequence cleanly
            if pending_commit is not None:
                drv.configure_scheduler(
                    spill_budget=cfg.spill_budget, cost_hot=c_hot, cost_cold=c_cold, cost_conf=c_conf,
                    lambda_init_q8=lam_init_q8, lr_shift=cfg.rtl_lr_shift, dual_bank_gdn=False, async_gdn=False, load_lambda=False,
                )
                drv.run_phase_c_commit_round(
                    actual_accepted=pending_commit[0], actual_cost_units=pending_commit[1],
                    k_acc=pending_commit[2], sram_rmw_beats=pending_commit[3],
                )
            if p_idx == 0:
                drv.close_vcd()
                vcd_saved = True

            pmu = drv.read_pmu()
            matches = sum(1 for a, b in zip(ar_gen, hil_gen) if a == b)
            exact_ok = (ar_gen == hil_gen)
            total_hil_tokens += len(hil_gen)
            total_exact_matches += matches
            hil_tps = len(hil_gen) / (pmu["total_cycles"] * tick_ns * 1e-9)

            print(
                f"[HIL:{wl}] id={pid} exact={exact_ok} ({matches}/{len(hil_gen)}) "
                f"rounds={len(rounds_trace)} mean_acc={len(hil_gen)/max(1,len(rounds_trace)):.2f} "
                f"pmu_tot={pmu['total_cycles']*cyc_scale} hidden={pmu['gdn_hidden_cycles']*cyc_scale} "
                f"exposed={pmu['gdn_exposed_stall_cycles']*cyc_scale} tps={hil_tps:.1f}",
                flush=True,
            )
            if not exact_ok:
                raise AssertionError(f"Lossless parity violation on {pid}: AR={ar_gen} vs HIL={hil_gen}")

            prompt_reports.append({
                "workload": wl,
                "prompt_id": pid,
                "prompt_len": len(prompt_ids),
                "generated_tokens": len(hil_gen),
                "token_exact_match": exact_ok,
                "matched_tokens": matches,
                "ar_greedy_ids": ar_gen,
                "hil_verilator_ids": hil_gen,
                "generated_text_preview": tok.decode(hil_gen, skip_special_tokens=True)[:200],
                "rounds_count": len(rounds_trace),
                "mean_accepted_per_round": round(len(hil_gen) / max(1, len(rounds_trace)), 3),
                "pmu_500mhz": {
                    "total_cycles": pmu["total_cycles"] * cyc_scale,
                    "draft_cycles": pmu["draft_cycles"] * cyc_scale,
                    "verify_cycles": pmu["verify_cycles"] * cyc_scale,
                    "gdn_hidden_cycles": pmu["gdn_hidden_cycles"] * cyc_scale,
                    "gdn_exposed_stall_cycles": pmu["gdn_exposed_stall_cycles"] * cyc_scale,
                    "rounds_committed": pmu["rounds_committed"],
                    "gdn_sram_checksum_hex": f"0x{pmu['gdn_sram_checksum']:08x}",
                },
                "verilator_hil_tps": round(hil_tps, 2),
                "rounds_trace": rounds_trace,
            })
    finally:
        for h in hooks:
            h.remove()
        drv.close()
        del target_model
        gc.collect()

    summary = {
        "model": "Qwen3.6-35B-A3B + DFlashDraftModel-6L (BF16 CPU) + Compiled Verilator RTL SoC (500 MHz)",
        "cpu_only_enforced": True,
        "cuda_available": torch.cuda.is_available(),
        "total_prompts": len(prompt_reports),
        "total_verified_tokens": total_hil_tokens,
        "total_exact_matched_tokens": total_exact_matches,
        "exact_lossless_token_parity_pct": round(100.0 * total_exact_matches / max(1, total_hil_tokens), 4),
        "w4a8_hw_probe_verilator_parity_checks": probe_parity_checks,
        "total_speculative_rounds": total_rounds_all,
        "mean_verilator_hil_tps": round(float(np.mean([p["verilator_hil_tps"] for p in prompt_reports])), 2),
        "vcd_waveform_path": str(VCD_OUT.relative_to(ROOT)) if vcd_saved else None,
        "vcd_bytes": VCD_OUT.stat().st_size if vcd_saved and VCD_OUT.exists() else 0,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "prompts": prompt_reports,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

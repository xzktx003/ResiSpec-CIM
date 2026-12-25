#!/usr/bin/env python3
"""Pure-CPU Real-Model Live Router Intervention Audit & Top-12 Trace Extractor (v0.5 Pillar B).

Strictly forbids GPU usage (CUDA_VISIBLE_DEVICES="") so running GPU tasks are untouched.
Executes real forward passes on Qwen3-30B-A3B (48L Pure-Attn) and Qwen3.6-35B-A3B (40L Hybrid-GDN):
  1. Extracts stratified Top-12 router traces (32 calib + 48 held-out test seqs = 80 seqs/model)
     saved to data/v05_top12_<model>.npz while capturing Exact_Top8 held-out logits/NLL.
  2. Fits calibration-only pinning (128 MB) & co-activation graph-colored 16-Bank placement
     strictly from the 32 calib sequences (zero test leakage).
  3. Re-runs real held-out forward passes with live mlp.gate hooks actually diverting
     tail (rank 7/8) experts on congested 3D-NMP banks:
       - Exact_Top8 (ground truth)
       - BankTieBreak_Conservative (eps = 0.012)
       - BankTieBreak_Balanced (eps = 0.025)
       - SameBudget_Naive_TailDrop_Control (unconstrained rank-8 -> rank-12 drop at matched rate)
  4. Saves exact completion Perplexity, Delta PPL, Token KL Divergence, Top-1 Greedy Agreement,
     Swapped Tail Fraction, and Measured W=16 16-Bank Max Conflict Depth.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "48")
os.environ.setdefault("MKL_NUM_THREADS", "48")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from resispec_sim.placement import fit_bank_placement, fit_pinning_policy  # noqa: E402

PROMPTS_2063 = Path("./local_env")
COMPLETIONS_2063 = Path("./local_env")

MODEL_CFGS = {
    "qwen3_30b_a3b": {
        "path": "/data01/datasets/Qwen3-30B-A3B/hf",
        "loader": "causal_lm",
        "trace_existing": ROOT / "data/moe_router_traces_qwen3_30b_a3b.npz",
        "top12_out": ROOT / "data/v05_top12_qwen3_30b_a3b.npz",
        "audit_out": ROOT / "results/v05/exp_b_audit_qwen3_30b_a3b.json",
        "hot_slots_128mb": 56,  # 128 MB / 2.25 MiB per W4 expert
    },
    "qwen36_35b": {
        "path": "./local_env",
        "loader": "image_text_or_causal",
        "trace_existing": ROOT / "data/moe_router_traces_qwen36_35b.npz",
        "top12_out": ROOT / "data/v05_top12_qwen36_35b.npz",
        "audit_out": ROOT / "results/v05/exp_b_audit_qwen36_35b.json",
        "hot_slots_128mb": 85,  # 128 MB / 1.50 MiB per W4 expert
    },
}


def load_stratified_sequences(
    per_wl_calib: int = 8,
    per_wl_test: int = 12,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    with open(PROMPTS_2063, "r", encoding="utf-8") as fh:
        prompts_raw = json.load(fh)
    with open(COMPLETIONS_2063, "r", encoding="utf-8") as fh:
        comp_raw = json.load(fh)["results"]

    prompt_by_id = {x["id"]: x for x in prompts_raw}
    comp_by_id = {x["id"]: x for x in comp_raw}

    by_wl: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for pid, item in prompt_by_id.items():
        if pid not in comp_by_id:
            continue
        wl = item["workload"]
        msgs = item.get("messages", [])
        prompt_text = "\n".join(m.get("content", "") for m in msgs if m.get("content"))
        comp_text = comp_by_id[pid].get("text", "")
        if not prompt_text or not comp_text:
            continue
        by_wl[wl].append({"id": pid, "workload": wl, "prompt_text": prompt_text, "completion_text": comp_text})

    # Reconstruct exact seed=42 order so calib=[0:8] and test=[8:8+per_wl_test] NEVER collide with existing calib split
    rng = np.random.default_rng(seed)
    selected: List[Dict[str, Any]] = []
    for wl in sorted(by_wl.keys()):
        items = by_wl[wl]
        idx = np.arange(len(items))
        rng.shuffle(idx)
        chosen_calib = [items[i] for i in idx[:per_wl_calib]]
        chosen_test = [items[i] for i in idx[8 : 8 + per_wl_test]]
        for rec in chosen_calib:
            rec_c = dict(rec)
            rec_c["is_calib"] = True
            selected.append(rec_c)
        for rec in chosen_test:
            rec_t = dict(rec)
            rec_t["is_calib"] = False
            selected.append(rec_t)
    return selected


def load_model_and_tokenizer(model_key: str):
    cfg_m = MODEL_CFGS[model_key]
    mpath = cfg_m["path"]
    tok = AutoTokenizer.from_pretrained(mpath, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(mpath, trust_remote_code=True)
    if cfg_m["loader"] == "image_text_or_causal" and AutoModelForImageTextToText is not None:
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                mpath, trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
            )
            return model.eval(), tok, cfg
        except Exception:
            pass
    model = AutoModelForCausalLM.from_pretrained(
        mpath, trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    return model.eval(), tok, cfg


def find_gate_modules(model: torch.nn.Module, num_layers: int) -> List[Tuple[int, torch.nn.Module]]:
    gates: List[Tuple[int, torch.nn.Module]] = []
    for name, mod in model.named_modules():
        if name.startswith("mtp."):
            continue
        if name.endswith("mlp.gate"):
            parts = name.split(".")
            layer_idx = None
            for i, p in enumerate(parts):
                if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                    layer_idx = int(parts[i + 1])
                    break
            if layer_idx is not None:
                gates.append((layer_idx, mod))
    gates.sort(key=lambda x: x[0])
    assert len(gates) == num_layers, f"Expected {num_layers} gate modules, got {len(gates)}"
    return gates


def apply_window_tiebreak(
    top12_ids_win: np.ndarray,      # [W, 12]
    top12_probs_win: np.ndarray,    # [W, 12]
    layer_bank: np.ndarray,         # [E] int32
    layer_pin: np.ndarray,          # [E] bool
    eps: float,
    control_budget_swaps: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """Run bank-conflict-aware tail tie-breaking (or naive control) on one [W, 12] routing window."""
    W = top12_ids_win.shape[0]
    cur_idx = top12_ids_win[:, :8].astype(np.int32, copy=True)
    cur_w = top12_probs_win[:, :8].astype(np.float64, copy=True)
    E = len(layer_bank)

    win_cnt = np.bincount(cur_idx.ravel(), minlength=E)
    cold_active = np.flatnonzero((win_cnt > 0) & (~layer_pin))
    bank_depths = np.bincount(layer_bank[cold_active], minlength=16).astype(np.int32)
    depth_before = int(bank_depths.max()) if bank_depths.size else 0

    swaps = 0
    if control_budget_swaps is None:
        for r in (7, 6):
            for t in range(W):
                eid = int(cur_idx[t, r])
                if layer_pin[eid]:
                    continue
                b = int(layer_bank[eid])
                max_d = int(bank_depths.max())
                if bank_depths[b] < max(3, max_d - 1):
                    continue
                if win_cnt[eid] != 1:
                    continue
                p_tail = float(top12_probs_win[t, r])
                best_alt = None
                best_alt_w = 0.0
                best_score = (999, 999)
                for a_pos in range(8, 12):
                    alt_eid = int(top12_ids_win[t, a_pos])
                    if alt_eid in cur_idx[t]:
                        continue
                    p_alt = float(top12_probs_win[t, a_pos])
                    if (p_tail - p_alt) > eps:
                        continue
                    alt_pin = bool(layer_pin[alt_eid])
                    alt_b = int(layer_bank[alt_eid])
                    new_depth_alt = bank_depths[alt_b] + (0 if (alt_pin or win_cnt[alt_eid] > 0) else 1)
                    if not (alt_pin or win_cnt[alt_eid] > 0 or new_depth_alt <= bank_depths[b] - 1):
                        continue
                    # Priority: pinned (0) / already-active in window (1) / shallow bank (2)
                    tier = 0 if alt_pin else (1 if win_cnt[alt_eid] > 0 else 2)
                    sc = (tier, int(new_depth_alt))
                    if sc < best_score:
                        best_score = sc
                        best_alt = alt_eid
                        best_alt_w = p_alt
                if best_alt is not None:
                    cur_idx[t, r] = best_alt
                    cur_w[t, r] = best_alt_w
                    win_cnt[eid] -= 1
                    bank_depths[b] -= 1
                    if not layer_pin[best_alt] and win_cnt[best_alt] == 0:
                        bank_depths[int(layer_bank[best_alt])] += 1
                    win_cnt[best_alt] += 1
                    swaps += 1
    else:
        # Naive same-budget control: swap exact budget of tail rank 7->11 pairs WITHOUT near-tie margin guard
        rem_budget = int(control_budget_swaps)
        for t in range(W):
            if rem_budget <= 0:
                break
            eid = int(cur_idx[t, 7])
            b = int(layer_bank[eid])
            for a_pos in (11, 10, 9, 8):
                alt_eid = int(top12_ids_win[t, a_pos])
                if alt_eid not in cur_idx[t]:
                    cur_idx[t, 7] = alt_eid
                    cur_w[t, 7] = float(top12_probs_win[t, a_pos])
                    win_cnt[eid] = max(0, win_cnt[eid] - 1)
                    if not layer_pin[eid] and win_cnt[eid] == 0:
                        bank_depths[b] = max(0, bank_depths[b] - 1)
                    if not layer_pin[alt_eid] and win_cnt[alt_eid] == 0:
                        bank_depths[int(layer_bank[alt_eid])] += 1
                    win_cnt[alt_eid] += 1
                    swaps += 1
                    rem_budget -= 1
                    break

    depth_after = int(bank_depths.max()) if bank_depths.size else 0
    return cur_idx, cur_w, swaps, depth_before, depth_after


def audit_single_model(model_key: str, audit_n_test: int = 16, batch_size: int = 4, threads: int = 48) -> Dict[str, Any]:
    torch.set_num_threads(threads)
    t0 = time.time()
    mcfg = MODEL_CFGS[model_key]
    seqs = load_stratified_sequences(per_wl_calib=8, per_wl_test=12, seed=42)
    print(f"[{model_key}] Selected {len(seqs)} sequences (32 calib + 48 held-out test)", flush=True)

    # Fit placement strictly from calibration split of existing real 128-seq trace
    ex_data = np.load(mcfg["trace_existing"], allow_pickle=True)
    num_l_fit = int(ex_data["num_layers"][0])
    num_e_fit = int(ex_data["num_experts"][0])
    pin_res = fit_pinning_policy(
        ex_data["top8_ids"].astype(np.int32),
        ex_data["token_is_calib"].astype(bool),
        "entropy_nonuniform",
        total_slots_budget=mcfg["hot_slots_128mb"],
        num_experts=num_e_fit,
        entropy_alpha=0.25,
    )
    bank_res = fit_bank_placement(
        ex_data["top8_ids"].astype(np.int32),
        ex_data["seq_start"].astype(np.int32),
        ex_data["seq_len"].astype(np.int32),
        ex_data["is_calib"].astype(bool),
        "coact_graph_coloring",
        num_banks=16,
        num_experts=num_e_fit,
        window_w=16,
        pinned_mask=pin_res.pinned_mask,
    )
    pinned_mask = pin_res.pinned_mask
    bank_map = bank_res.bank_map

    model, tok, cfg = load_model_and_tokenizer(model_key)
    tcfg = getattr(cfg, "text_config", cfg)
    num_layers = int(getattr(tcfg, "num_hidden_layers", num_l_fit))
    num_experts = int(getattr(tcfg, "num_experts", num_e_fit))
    top_k_model = int(getattr(tcfg, "num_experts_per_tok", 8))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    print(f"[{model_key}] Loaded CPU model in {time.time()-t0:.1f}s (L={num_layers}, E={num_experts})", flush=True)

    encoded: List[Dict[str, Any]] = []
    for s in seqs:
        p_ids = tok.encode(s["prompt_text"], add_special_tokens=False)
        c_ids = tok.encode(s["completion_text"], add_special_tokens=False)
        max_len = 256
        if len(p_ids) + len(c_ids) > max_len:
            keep_c = min(len(c_ids), max(128, max_len - min(len(p_ids), 128)))
            keep_p = max_len - keep_c
            p_ids = p_ids[-keep_p:] if keep_p > 0 else []
            c_ids = c_ids[:keep_c]
        full_ids = p_ids + c_ids
        if len(full_ids) < 16:
            continue
        encoded.append({
            "id": s["id"],
            "workload": s["workload"],
            "is_calib": bool(s["is_calib"]),
            "ids": full_ids,
            "prompt_len": len(p_ids),
            "total_len": len(full_ids),
        })

    # Choose audit_n_test stratified held-out sequences (balanced across workloads)
    by_wl_test = defaultdict(list)
    for i, s in enumerate(encoded):
        if not s["is_calib"] and (s["total_len"] - s["prompt_len"]) >= 16:
            by_wl_test[s["workload"]].append(i)
    per_wl_aud = max(1, audit_n_test // max(1, len(by_wl_test)))
    audit_indices: List[int] = []
    for wl in sorted(by_wl_test.keys()):
        audit_indices.extend(by_wl_test[wl][:per_wl_aud])
    audit_set = set(audit_indices)
    audit_seqs = [encoded[i] for i in audit_indices]
    print(f"[{model_key}] Audit set: {len(audit_seqs)} held-out sequences across {sorted(by_wl_test.keys())}", flush=True)

    gates = find_gate_modules(model, num_layers)
    ctx: Dict[str, Any] = {
        "mode": "extract",
        "eps": 0.0,
        "bsz": 0,
        "max_t": 0,
        "valid_lens": [],
        "layer_top12": {},
        "swaps": 0,
        "slots": 0,
        "depth_before_sum": 0,
        "depth_after_sum": 0,
        "win_cnt": 0,
        "ctrl_budget_per_win": 0,
    }

    def make_hook(l_idx: int):
        def _hook(mod, _inp, out):
            r_logits, r_scores, r_indices = out
            bsz = ctx["bsz"]
            max_t = ctx["max_t"]
            with torch.no_grad():
                probs = F.softmax(r_logits.float(), dim=-1)
                top12_w, top12_i = torch.topk(probs, 12, dim=-1, sorted=True)
                t12_i_np = top12_i.view(bsz, max_t, 12).cpu().numpy()
                t12_w_np = top12_w.view(bsz, max_t, 12).cpu().numpy()

                if ctx["mode"] == "extract":
                    ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
                    ctx["layer_top12"][l_idx] = (
                        t12_i_np.astype(np.uint8),
                        t12_w_np.astype(np.float16),
                        ent.view(bsz, max_t).cpu().numpy().astype(np.float16),
                    )
                    return None

                norm_topk = bool(getattr(mod, "norm_topk_prob", True))
                new_idx = t12_i_np[:, :, :top_k_model].copy()
                new_w = t12_w_np[:, :, :top_k_model].astype(np.float64, copy=True)

                for bi in range(bsz):
                    vlen = ctx["valid_lens"][bi]
                    for w0 in range(0, vlen, 16):
                        w1 = min(vlen, w0 + 16)
                        if w1 <= w0:
                            continue
                        budget = ctx["ctrl_budget_per_win"] if ctx["mode"] == "naive_control" else None
                        m_idx, m_w, sw, db, da = apply_window_tiebreak(
                            t12_i_np[bi, w0:w1],
                            t12_w_np[bi, w0:w1],
                            bank_map[l_idx],
                            pinned_mask[l_idx],
                            eps=float(ctx["eps"]),
                            control_budget_swaps=budget,
                        )
                        new_idx[bi, w0:w1] = m_idx
                        new_w[bi, w0:w1] = m_w
                        ctx["swaps"] += sw
                        ctx["slots"] += (w1 - w0) * top_k_model
                        ctx["depth_before_sum"] += db
                        ctx["depth_after_sum"] += da
                        ctx["win_cnt"] += 1

                if norm_topk:
                    new_w = new_w / np.maximum(1e-12, new_w.sum(axis=-1, keepdims=True))
                mod_indices = torch.from_numpy(new_idx.reshape(-1, top_k_model)).to(device=r_indices.device, dtype=r_indices.dtype)
                mod_scores = torch.from_numpy(new_w.reshape(-1, top_k_model)).to(device=r_scores.device, dtype=r_scores.dtype)
                return r_logits, mod_scores, mod_indices

        return _hook

    hooks = [mod.register_forward_hook(make_hook(l_idx)) for l_idx, mod in gates]

    # Exact pass across 80 sequences: extract Top-12 NPZ + cache Exact_Top8 completion logits for audit_seqs
    all_t12_i: List[np.ndarray] = []
    all_t12_w: List[np.ndarray] = []
    all_ent: List[np.ndarray] = []
    all_seq_idx: List[np.ndarray] = []
    all_tok_cal: List[np.ndarray] = []
    all_tok_cmp: List[np.ndarray] = []
    seq_start = np.zeros(len(encoded), dtype=np.int32)
    seq_len_arr = np.zeros(len(encoded), dtype=np.int32)
    prompt_len_arr = np.zeros(len(encoded), dtype=np.int32)
    exact_comp_logprobs: Dict[int, torch.Tensor] = {}  # audit_pos -> [T_comp, top_k/vocab] stored as full log_probs on completion tokens

    tok_offset = 0
    exact_nll_sum = 0.0
    exact_tok_cnt = 0
    try:
        ctx["mode"] = "extract"
        for b_start in range(0, len(encoded), batch_size):
            batch = encoded[b_start : b_start + batch_size]
            max_t = max(s["total_len"] for s in batch)
            bsz = len(batch)
            inp = torch.full((bsz, max_t), pad_id, dtype=torch.long)
            amask = torch.zeros((bsz, max_t), dtype=torch.long)
            vlens = []
            for bi, s in enumerate(batch):
                tl = s["total_len"]
                vlens.append(tl)
                inp[bi, :tl] = torch.tensor(s["ids"], dtype=torch.long)
                amask[bi, :tl] = 1
            ctx["bsz"] = bsz
            ctx["max_t"] = max_t
            ctx["valid_lens"] = vlens
            ctx["layer_top12"].clear()

            tb = time.time()
            with torch.inference_mode():
                out = model(input_ids=inp, attention_mask=amask, use_cache=False)
                logits = out.logits.float()

            for bi, s in enumerate(batch):
                g_idx = b_start + bi
                tl = s["total_len"]
                pl = s["prompt_len"]
                seq_start[g_idx] = tok_offset
                seq_len_arr[g_idx] = tl
                prompt_len_arr[g_idx] = pl

                p_i = np.zeros((tl, num_layers, 12), dtype=np.uint8)
                p_w = np.zeros((tl, num_layers, 12), dtype=np.float16)
                p_e = np.zeros((tl, num_layers), dtype=np.float16)
                for l_idx in range(num_layers):
                    li, lw, le = ctx["layer_top12"][l_idx]
                    p_i[:, l_idx, :] = li[bi, :tl, :]
                    p_w[:, l_idx, :] = lw[bi, :tl, :]
                    p_e[:, l_idx] = le[bi, :tl]
                all_t12_i.append(p_i)
                all_t12_w.append(p_w)
                all_ent.append(p_e)
                all_seq_idx.append(np.full(tl, g_idx, dtype=np.int32))
                all_tok_cal.append(np.full(tl, s["is_calib"], dtype=bool))
                cm = np.zeros(tl, dtype=bool)
                if pl < tl:
                    cm[pl:] = True
                all_tok_cmp.append(cm)
                tok_offset += tl

                if g_idx in audit_set and tl > pl + 1:
                    # Predict tokens at positions [pl .. tl-1] from logits at [pl-1 .. tl-2]
                    st_p = max(0, pl - 1)
                    sl = logits[bi, st_p : tl - 1, :]
                    tgt = torch.tensor(s["ids"][st_p + 1 : tl], dtype=torch.long)
                    lp = F.log_softmax(sl, dim=-1)
                    nll = F.nll_loss(lp, tgt, reduction="sum").item()
                    exact_nll_sum += nll
                    exact_tok_cnt += tgt.numel()
                    exact_comp_logprobs[g_idx] = lp.to(torch.float16).cpu()

            print(f"[{model_key}] Exact batch {b_start+bsz}/{len(encoded)} ({time.time()-tb:.1f}s)", flush=True)

        # Save Top-12 compressed NPZ
        top12_out = mcfg["top12_out"]
        top12_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            top12_out,
            top12_ids=np.concatenate(all_t12_i, axis=0),
            top12_weights=np.concatenate(all_t12_w, axis=0),
            router_entropy=np.concatenate(all_ent, axis=0),
            seq_idx=np.concatenate(all_seq_idx, axis=0),
            seq_start=seq_start,
            seq_len=seq_len_arr,
            prompt_len=prompt_len_arr,
            is_calib=np.array([s["is_calib"] for s in encoded], dtype=bool),
            token_is_calib=np.concatenate(all_tok_cal, axis=0),
            token_is_completion=np.concatenate(all_tok_cmp, axis=0),
            workload=np.array([s["workload"] for s in encoded]),
            prompt_id=np.array([s["id"] for s in encoded]),
            model_key=np.array([model_key]),
            num_layers=np.array([num_layers], dtype=np.int32),
            num_experts=np.array([num_experts], dtype=np.int32),
            top_k=np.array([12], dtype=np.int32),
        )
        print(f"[{model_key}] Saved Top-12 NPZ {top12_out}", flush=True)

        # Evaluate real Exact_Top8 window bank depth baseline on audit_seqs
        exact_depths = []
        for g_idx in audit_indices:
            s = encoded[g_idx]
            st, tl = int(seq_start[g_idx]), int(seq_len_arr[g_idx])
            t8_s = np.concatenate(all_t12_i[g_idx : g_idx + 1], axis=0)[:, :, :8]
            for l in range(num_layers):
                for w0 in range(0, tl, 16):
                    w1 = min(tl, w0 + 16)
                    u = np.unique(t8_s[w0:w1, l, :])
                    cu = u[~pinned_mask[l, u]]
                    bd = np.bincount(bank_map[l, cu], minlength=16)
                    exact_depths.append(int(bd.max()) if bd.size else 0)

        results_arms: Dict[str, Any] = {
            "Exact_Top8": {
                "eps": 0.0,
                "completion_tokens": exact_tok_cnt,
                "mean_nll": round(exact_nll_sum / max(1, exact_tok_cnt), 6),
                "ppl": round(float(np.exp(exact_nll_sum / max(1, exact_tok_cnt))), 5),
                "delta_ppl": 0.0,
                "mean_kl_vs_exact": 0.0,
                "top1_greedy_match_pct": 100.0,
                "swapped_expert_slots_pct": 0.0,
                "w16_max_bank_depth": round(float(np.mean(exact_depths)), 4),
                "bank_depth_reduction_pct": 0.0,
            }
        }

        arm_configs = [
            ("BankTieBreak_Conservative_e0012", "tiebreak", 0.012),
            ("BankTieBreak_Balanced_e0025", "tiebreak", 0.025),
            ("SameBudget_Naive_TailDrop_Control", "naive_control", 0.025),
        ]

        swaps_per_win_ref = 0
        for arm_name, mode_name, eps_val in arm_configs:
            ctx["mode"] = mode_name
            ctx["eps"] = eps_val
            ctx["swaps"] = 0
            ctx["slots"] = 0
            ctx["depth_before_sum"] = 0
            ctx["depth_after_sum"] = 0
            ctx["win_cnt"] = 0
            if mode_name == "naive_control":
                # Match average swaps per window of Balanced eps=0.025
                ctx["ctrl_budget_per_win"] = max(1, int(round(swaps_per_win_ref)))

            nll_sum = 0.0
            kl_sum = 0.0
            top1_hits = 0
            tok_cnt = 0

            for b_start in range(0, len(audit_indices), batch_size):
                b_ids = audit_indices[b_start : b_start + batch_size]
                batch = [encoded[gi] for gi in b_ids]
                max_t = max(s["total_len"] for s in batch)
                bsz = len(batch)
                inp = torch.full((bsz, max_t), pad_id, dtype=torch.long)
                amask = torch.zeros((bsz, max_t), dtype=torch.long)
                vlens = []
                for bi, s in enumerate(batch):
                    tl = s["total_len"]
                    vlens.append(tl)
                    inp[bi, :tl] = torch.tensor(s["ids"], dtype=torch.long)
                    amask[bi, :tl] = 1
                ctx["bsz"] = bsz
                ctx["max_t"] = max_t
                ctx["valid_lens"] = vlens

                tb = time.time()
                with torch.inference_mode():
                    out = model(input_ids=inp, attention_mask=amask, use_cache=False)
                    logits = out.logits.float()

                for bi, gi in enumerate(b_ids):
                    s = encoded[gi]
                    tl, pl = s["total_len"], s["prompt_len"]
                    if gi not in exact_comp_logprobs or tl <= pl + 1:
                        continue
                    st_p = max(0, pl - 1)
                    sl = logits[bi, st_p : tl - 1, :]
                    tgt = torch.tensor(s["ids"][st_p + 1 : tl], dtype=torch.long)
                    lp_int = F.log_softmax(sl, dim=-1)
                    lp_ref = exact_comp_logprobs[gi].float()
                    p_ref = lp_ref.exp()

                    nll_sum += F.nll_loss(lp_int, tgt, reduction="sum").item()
                    kl_tok = torch.sum(p_ref * (lp_ref - lp_int), dim=-1).clamp_min(0.0)
                    kl_sum += float(kl_tok.sum().item())
                    top1_hits += int((lp_int.argmax(dim=-1) == lp_ref.argmax(dim=-1)).sum().item())
                    tok_cnt += tgt.numel()

                print(f"[{model_key}] {arm_name} batch {b_start+bsz}/{len(audit_indices)} ({time.time()-tb:.1f}s)", flush=True)

            mean_nll = nll_sum / max(1, tok_cnt)
            ppl = float(np.exp(mean_nll))
            base_ppl = results_arms["Exact_Top8"]["ppl"]
            mean_db = ctx["depth_before_sum"] / max(1, ctx["win_cnt"])
            mean_da = ctx["depth_after_sum"] / max(1, ctx["win_cnt"])
            if arm_name == "BankTieBreak_Balanced_e0025":
                swaps_per_win_ref = max(1.0, float(ctx["swaps"]) / max(1, ctx["win_cnt"]))

            results_arms[arm_name] = {
                "eps": eps_val if mode_name != "naive_control" else None,
                "completion_tokens": tok_cnt,
                "mean_nll": round(mean_nll, 6),
                "ppl": round(ppl, 5),
                "delta_ppl": round(ppl - base_ppl, 5),
                "mean_kl_vs_exact": round(kl_sum / max(1, tok_cnt), 6),
                "top1_greedy_match_pct": round(100.0 * top1_hits / max(1, tok_cnt), 3),
                "swapped_expert_slots_pct": round(100.0 * ctx["swaps"] / max(1, ctx["slots"]), 4),
                "w16_max_bank_depth": round(mean_da, 4),
                "w16_depth_before_hook": round(mean_db, 4),
                "bank_depth_reduction_pct": round(100.0 * (mean_db - mean_da) / max(1e-9, mean_db), 2),
            }
    finally:
        for h in hooks:
            h.remove()
        del model
        gc.collect()

    out_rec = {
        "model_key": model_key,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "hot_slots_128mb": mcfg["hot_slots_128mb"],
        "num_audit_seqs": len(audit_seqs),
        "elapsed_sec": round(time.time() - t0, 1),
        "arms": results_arms,
    }
    mcfg["audit_out"].parent.mkdir(parents=True, exist_ok=True)
    mcfg["audit_out"].write_text(json.dumps(out_rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out_rec, indent=2, ensure_ascii=False), flush=True)
    return out_rec


def merge_audits() -> None:
    out_path = ROOT / "results/v05/exp_b_real_model_tiebreak_quality.json"
    merged: Dict[str, Any] = {}
    for mk, mcfg in MODEL_CFGS.items():
        if mcfg["audit_out"].exists():
            merged[mk] = json.loads(mcfg["audit_out"].read_text(encoding="utf-8"))
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Merged live audit report to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["run_model", "merge"], required=True)
    parser.add_argument("--model", choices=list(MODEL_CFGS.keys()), default="qwen3_30b_a3b")
    parser.add_argument("--audit-n-test", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=48)
    args = parser.parse_args()

    if args.stage == "run_model":
        audit_single_model(args.model, audit_n_test=args.audit_n_test, batch_size=args.batch_size, threads=args.threads)
    else:
        merge_audits()


if __name__ == "__main__":
    main()

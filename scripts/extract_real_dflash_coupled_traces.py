#!/usr/bin/env python3
"""Pure-CPU Extraction of Real Coupled DFlash Confidence, Acceptance & Trained W4A8 Routing Probes.

Zero GPU interference: enforces CUDA_VISIBLE_DEVICES="" before importing torch.
Extracts:
  1. Real target model 40L/48L top-8 MoE routing traces (aligned 1:1 with chat-templated greedy completions)
  2. Real DFlash block-diffusion (block_size=16) pre-lm_head hidden states, per-position top-1 probabilities,
     top1-top2 probability margins, and exact causal greedy acceptance lengths (1..16)
  3. Real PyTorch-trained W4A8 (and FP16) 4-layer linear routing probes trained STRICTLY on is_calib == True
     mapping DFlash pre-lm_head hidden states -> target representative-layer top-8 experts.

Outputs:
  - data/real_coupled_dflash_qwen36_35b.npz
  - data/real_coupled_dflash_qwen3_30b.npz
  - results/real_probe_training_summary.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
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
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


ROOT = Path(__file__).resolve().parents[1]
PROMPTS_364 = Path("./local_env")
QWEN36_COMP = Path("./local_env")
QWEN8B_COMP = Path("./local_env")

MODEL_CFG = {
    "qwen36": {
        "target_path": "./local_env",
        "draft_path": "./local_env",
        "comp_path": QWEN36_COMP,
        "loader": "image_text_or_causal",
        "probe_layers": (0, 8, 15, 21),
    },
    "qwen3_8b": {
        "target_path": "/data01/datasets/Qwen3-8B/hf",
        "draft_path": "./local_env",
        "comp_path": QWEN8B_COMP,
        "loader": "causal",
        "probe_layers": (0, 8, 15, 21),
    },
    "qwen3_30b": {
        "target_path": "/data01/datasets/Qwen3-30B-A3B/hf",
        "draft_path": "./local_env",
        "comp_path": QWEN8B_COMP,
        "loader": "causal",
        "probe_layers": (0, 12, 24, 36),
    },
}


def load_stratified_sequences(
    comp_path: Path,
    tok: Any,
    per_wl_calib: int = 8,
    per_wl_test: int = 24,
    max_seq_len: int = 320,
    seed: int = 42,
    smoke_test: bool = False,
) -> List[Dict[str, Any]]:
    with open(PROMPTS_364, "r", encoding="utf-8") as fh:
        prompts_by_id = {r["id"]: r for r in json.load(fh)}
    with open(comp_path, "r", encoding="utf-8") as fh:
        comp_list = json.load(fh)["results"]

    by_wl: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in comp_list:
        pid = r["id"]
        wl = r["workload"]
        if wl not in ("humaneval", "math500", "gsm8k", "specbench"):
            continue
        if pid not in prompts_by_id or not r.get("text"):
            continue
        p_txt = tok.apply_chat_template(
            prompts_by_id[pid]["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        c_ids = tok.encode(r["text"], add_special_tokens=False)
        if tok.eos_token_id is not None and (not c_ids or c_ids[-1] != tok.eos_token_id):
            c_ids = c_ids + [int(tok.eos_token_id)]
        if len(p_ids) > max_seq_len - 48:
            p_ids = p_ids[-(max_seq_len - 48) :]
        max_c = max_seq_len - len(p_ids)
        c_ids = c_ids[:max_c]
        if len(c_ids) < 20:
            continue
        full_ids = p_ids + c_ids
        by_wl[wl].append(
            {
                "id": pid,
                "workload": wl,
                "prompt_len": len(p_ids),
                "total_len": len(full_ids),
                "ids": full_ids,
                "logged_acc": float(r.get("spec_accept_length", 0.0)),
            }
        )

    if smoke_test:
        out = []
        for wl in ("humaneval", "gsm8k", "specbench"):
            if by_wl[wl]:
                rec = dict(by_wl[wl][0])
                rec["is_calib"] = (wl == "gsm8k")
                out.append(rec)
        return out

    rng = np.random.default_rng(seed)
    selected: List[Dict[str, Any]] = []
    for wl in ("gsm8k", "humaneval", "math500", "specbench"):
        items = by_wl[wl]
        idx = np.arange(len(items))
        rng.shuffle(idx)
        need = per_wl_calib + per_wl_test
        if len(idx) < need:
            raise RuntimeError(f"Workload {wl} has {len(idx)} items, need {need}")
        for j, i_sel in enumerate(idx[:need]):
            rec = dict(items[int(i_sel)])
            rec["is_calib"] = j < per_wl_calib
            selected.append(rec)
    return selected


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    v = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(v + eps)).to(weight.dtype) * weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


class StandaloneDFlashRunner:
    """Exact vectorized PyTorch CPU runner for DFlashDraftModel (block_size=16)."""

    def __init__(self, draft_dir: Path, dtype: torch.dtype = torch.bfloat16) -> None:
        with open(draft_dir / "config.json", "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.cfg = cfg
        dcfg = cfg.get("dflash_config", {})
        self.block_size = int(cfg.get("block_size", dcfg.get("block_size", 16)))
        self.mask_token_id = int(dcfg.get("mask_token_id", cfg.get("mask_token_id")))
        self.target_layer_ids: List[int] = list(dcfg["target_layer_ids"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim", self.hidden_size // self.num_heads))
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.scaling = self.head_dim ** -0.5

        rope_params = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
        self.rope_theta = float(rope_params.get("rope_theta", cfg.get("rope_theta", 1000000.0)))
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim))
        )
        pos = torch.arange(0, 1024, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_table = emb.cos().to(dtype)  # [1024, head_dim]
        self.sin_table = emb.sin().to(dtype)

        self.weights: Dict[str, torch.Tensor] = {}
        with safe_open(str(draft_dir / "model.safetensors"), framework="pt") as f:
            for k in f.keys():
                nk = k[len("model.") :] if k.startswith("model.") else k
                self.weights[nk] = f.get_tensor(k).to(dtype).contiguous()

    @torch.inference_mode()
    def forward_all_anchors(
        self,
        seq_ids: torch.Tensor,         # [T] long
        tap_hidden: torch.Tensor,      # [T, num_taps * H] bf16
        embed_weight: torch.Tensor,    # [V, H] bf16
        prompt_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run DFlash block=16 over all completion anchors start in [prompt_len, T-2].

        Returns:
          anchors: [M] long token indices in seq
          pred_hidden: [M, block_size, H] bf16 (index 0 is anchor, indices 1..15 predict start+1..start+15)
        """
        T = int(seq_ids.shape[0])
        B = self.block_size
        anchors = torch.arange(prompt_len, T - 1, dtype=torch.long)
        M = int(anchors.shape[0])
        if M == 0:
            return anchors, torch.empty((0, B, self.hidden_size), dtype=embed_weight.dtype)

        # Project context features once: [T, num_taps * H] -> [T, H]
        ctx = F.linear(tap_hidden, self.weights["fc.weight"])
        ctx = rms_norm(ctx, self.weights["hidden_norm.weight"], self.eps)

        # Precompute K_ctx_rot and V_ctx per layer for positions 0..T-1
        cos_ctx = self.cos_table[:T].unsqueeze(0)  # [1, T, D]
        sin_ctx = self.sin_table[:T].unsqueeze(0)
        k_ctx_layers: List[torch.Tensor] = []
        v_ctx_layers: List[torch.Tensor] = []
        for l in range(self.num_layers):
            p = f"layers.{l}.self_attn"
            kc = F.linear(ctx, self.weights[f"{p}.k_proj.weight"]).view(T, self.num_kv_heads, self.head_dim)
            vc = F.linear(ctx, self.weights[f"{p}.v_proj.weight"]).view(T, self.num_kv_heads, self.head_dim)
            kc = rms_norm(kc, self.weights[f"{p}.k_norm.weight"], self.eps).transpose(0, 1)  # [H_kv, T, D]
            kc_rot = (kc * cos_ctx) + (rotate_half(kc) * sin_ctx)
            k_ctx_layers.append(kc_rot)
            v_ctx_layers.append(vc.transpose(0, 1))  # [H_kv, T, D]

        # Build [M, B] token block: [tok[anchor], mask, ..., mask]
        block_ids = torch.full((M, B), self.mask_token_id, dtype=torch.long)
        block_ids[:, 0] = seq_ids[anchors]
        h_all = F.embedding(block_ids, embed_weight)  # [M, B, H]

        # Evaluate in chunks of 32 anchors for peak CPU cache speed & bounded memory
        out_chunks: List[torch.Tensor] = []
        t_pos = torch.arange(T, dtype=torch.long).view(1, T)
        chunk_sz = 32
        for c0 in range(0, M, chunk_sz):
            c1 = min(M, c0 + chunk_sz)
            C = c1 - c0
            a_c = anchors[c0:c1]  # [C]
            pos_b = a_c.unsqueeze(1) + torch.arange(B, dtype=torch.long).unsqueeze(0)  # [C, B]
            cos_b = self.cos_table[pos_b].unsqueeze(1)  # [C, 1, B, D]
            sin_b = self.sin_table[pos_b].unsqueeze(1)

            # Attention mask [C, 1, B, T + B]: ctx j < a_c valid, block j valid
            ctx_ok = t_pos < a_c.unsqueeze(1)  # [C, T]
            blk_ok = torch.ones((C, B), dtype=torch.bool)
            full_ok = torch.cat([ctx_ok, blk_ok], dim=1)  # [C, T + B]
            attn_mask = full_ok[:, None, None, :].expand(C, 1, B, T + B)

            h = h_all[c0:c1]  # [C, B, H]
            for l in range(self.num_layers):
                lp = f"layers.{l}"
                res = h
                hn = rms_norm(h, self.weights[f"{lp}.input_layernorm.weight"], self.eps)

                q = F.linear(hn, self.weights[f"{lp}.self_attn.q_proj.weight"]).view(C, B, self.num_heads, self.head_dim)
                q = rms_norm(q, self.weights[f"{lp}.self_attn.q_norm.weight"], self.eps).transpose(1, 2)  # [C, H_q, B, D]
                q_rot = (q * cos_b) + (rotate_half(q) * sin_b)

                kb = F.linear(hn, self.weights[f"{lp}.self_attn.k_proj.weight"]).view(C, B, self.num_kv_heads, self.head_dim)
                kb = rms_norm(kb, self.weights[f"{lp}.self_attn.k_norm.weight"], self.eps).transpose(1, 2)  # [C, H_kv, B, D]
                kb_rot = (kb * cos_b) + (rotate_half(kb) * sin_b)

                vb = F.linear(hn, self.weights[f"{lp}.self_attn.v_proj.weight"]).view(C, B, self.num_kv_heads, self.head_dim).transpose(1, 2)

                kc_c = k_ctx_layers[l].unsqueeze(0).expand(C, -1, -1, -1)
                vc_c = v_ctx_layers[l].unsqueeze(0).expand(C, -1, -1, -1)
                k_cat = torch.cat([kc_c, kb_rot], dim=2)  # [C, H_kv, T + B, D]
                v_cat = torch.cat([vc_c, vb], dim=2)

                if self.kv_groups > 1:
                    k_cat = k_cat.repeat_interleave(self.kv_groups, dim=1)
                    v_cat = v_cat.repeat_interleave(self.kv_groups, dim=1)

                attn_out = F.scaled_dot_product_attention(
                    q_rot, k_cat, v_cat, attn_mask=attn_mask, scale=self.scaling
                )  # [C, H_q, B, D]
                attn_out = attn_out.transpose(1, 2).contiguous().view(C, B, self.num_heads * self.head_dim)
                h = res + F.linear(attn_out, self.weights[f"{lp}.self_attn.o_proj.weight"])

                res = h
                hm = rms_norm(h, self.weights[f"{lp}.post_attention_layernorm.weight"], self.eps)
                gate_u = F.silu(F.linear(hm, self.weights[f"{lp}.mlp.gate_proj.weight"])) * F.linear(
                    hm, self.weights[f"{lp}.mlp.up_proj.weight"]
                )
                h = res + F.linear(gate_u, self.weights[f"{lp}.mlp.down_proj.weight"])

            h = rms_norm(h, self.weights["norm.weight"], self.eps)
            out_chunks.append(h)

        return anchors, torch.cat(out_chunks, dim=0)


def _get_backbone_modules(model: nn.Module) -> Tuple[Any, nn.ModuleList, nn.Module, nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        return lm.embed_tokens, lm.layers, lm.norm, model.lm_head
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.embed_tokens, model.model.layers, model.model.norm, model.lm_head
    raise RuntimeError("Unrecognized HuggingFace causal/multimodal model structure.")


def load_target_model(model_path: str, loader: str):
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if loader == "image_text_or_causal" and AutoModelForImageTextToText is not None:
        try:
            m = AutoModelForImageTextToText.from_pretrained(
                model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
            )
            return m.eval(), tok
        except Exception:
            pass
    m = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    return m.eval(), tok


def _quantize_w4_group128(w: torch.Tensor) -> torch.Tensor:
    """Symmetric W4 RTN quantization along input dim (group_size=128)."""
    out_f, in_f = w.shape
    g = 128
    pad = (g - (in_f % g)) % g
    w_pad = F.pad(w.float(), (0, pad)) if pad > 0 else w.float()
    w_g = w_pad.view(out_f, -1, g)
    amax = w_g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / 7.0
    q = torch.round(torch.clamp(w_g / scale, -8.0, 7.0)) * scale
    return q.view(out_f, -1)[:, :in_f]


def _quantize_a8_per_token(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / 127.0
    return torch.round(torch.clamp(xf / scale, -127.0, 127.0)) * scale


def train_and_eval_w4a8_probes(
    calib_h: torch.Tensor,          # [N_cal_pairs, H_draft] fp32
    calib_targets: torch.Tensor,    # [N_cal_pairs, 4, K_top] int64 expert IDs
    calib_weights: torch.Tensor,    # [N_cal_pairs, 4, K_top] fp32 gate weights
    all_pred_h: torch.Tensor,       # [N_tok, B, H_draft] fp16/bf16 (only valid anchors populated)
    valid_anchor_mask: np.ndarray,  # [N_tok] bool
    true_top8: np.ndarray,          # [N_tok, L, K_top] uint8
    probe_layers: Tuple[int, ...],
    num_experts: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Train 4-layer linear probe (4 * H_draft * E, zero bias) strictly on calib_h -> eval W4A8 & FP16."""
    torch.manual_seed(seed)
    n_cal, h_dim = calib_h.shape
    n_probe = len(probe_layers)
    top_k = calib_targets.shape[-1]

    # DFlash already ends with RMSNorm; direct W4A8 linear projection requires zero extra vector-norm hardware
    w_fp16 = torch.zeros((n_probe, num_experts, h_dim), dtype=torch.float32)
    w_w4 = torch.zeros((n_probe, num_experts, h_dim), dtype=torch.float32)

    calib_x = calib_h.float()
    probe_metrics: Dict[str, Any] = {"probe_layers": list(probe_layers), "h_dim": h_dim, "num_experts": num_experts}

    for pi in range(n_probe):
        y_prob = torch.zeros((n_cal, num_experts), dtype=torch.float32)
        y_multi = torch.zeros((n_cal, num_experts), dtype=torch.float32)
        t_ids = calib_targets[:, pi, :].long()
        t_w = calib_weights[:, pi, :].float()
        y_prob.scatter_(1, t_ids, t_w)
        y_multi.scatter_(1, t_ids, 1.0)
        y_prob = y_prob / y_prob.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        lin = nn.Linear(h_dim, num_experts, bias=False)
        nn.init.normal_(lin.weight, std=0.02)
        opt = torch.optim.AdamW(lin.parameters(), lr=4e-3, weight_decay=2e-4)
        bs = min(2048, n_cal)
        perm_gen = torch.Generator().manual_seed(seed + pi)
        for epoch in range(30):
            perm = torch.randperm(n_cal, generator=perm_gen)
            for b0 in range(0, n_cal, bs):
                idx = perm[b0 : b0 + bs]
                xb = calib_x[idx]
                logits = lin(xb)
                loss_kl = F.kl_div(F.log_softmax(logits, dim=-1), y_prob[idx], reduction="batchmean")
                pos_w = torch.tensor(float(num_experts - top_k) / float(top_k))
                loss_bce = F.binary_cross_entropy_with_logits(logits, y_multi[idx], pos_weight=pos_w)
                loss = loss_kl + 0.35 * loss_bce
                opt.zero_grad()
                loss.backward()
                opt.step()

        with torch.no_grad():
            w_f = lin.weight.detach().float()
            w_fp16[pi] = w_f
            w_w4[pi] = _quantize_w4_group128(w_f)

    # Evaluate on all valid anchor positions (chunked over anchors)
    n_tok, B_blk, _ = all_pred_h.shape
    pred_fp16 = np.zeros((n_tok, B_blk, n_probe, top_k), dtype=np.uint8)
    pred_w4a8 = np.zeros((n_tok, B_blk, n_probe, top_k), dtype=np.uint8)
    anchor_indices = np.flatnonzero(valid_anchor_mask)

    with torch.no_grad():
        for c0 in range(0, len(anchor_indices), 256):
            idx = anchor_indices[c0 : c0 + 256]
            hx_n = all_pred_h[idx].float()  # [C, B, H]
            hx_q8 = _quantize_a8_per_token(hx_n)
            for pi, pl in enumerate(probe_layers):
                lg_fp = hx_n @ w_fp16[pi].t()
                lg_q = hx_q8 @ w_w4[pi].t()
                top_fp = torch.topk(lg_fp, top_k, dim=-1).indices.cpu().numpy().astype(np.uint8)
                top_q = torch.topk(lg_q, top_k, dim=-1).indices.cpu().numpy().astype(np.uint8)
                pred_fp16[idx, :, pi, :] = top_fp
                pred_w4a8[idx, :, pi, :] = top_q

    probe_metrics["w4_weight_bytes"] = int(n_probe * h_dim * num_experts // 2)
    return pred_w4a8, pred_fp16, probe_metrics


def run_extraction(
    model_key: str,
    out_path: Path,
    threads: int = 64,
    smoke_test: bool = False,
    max_seq_len: int = 320,
    batch_size: int = 8,
    reused_draft_npz: Optional[Path] = None,
) -> Dict[str, Any]:
    torch.set_num_threads(threads)
    t0 = time.time()
    cfg_m = MODEL_CFG[model_key]
    draft_dir = Path(cfg_m["draft_path"])
    probe_layers = cfg_m["probe_layers"]

    print(f"[{model_key}] Loading target model from {cfg_m['target_path']} on CPU ({threads} threads, bs={batch_size})...", flush=True)
    target_model, tok = load_target_model(cfg_m["target_path"], cfg_m["loader"])
    embed_mod, layers_mod, norm_mod, lm_head_mod = _get_backbone_modules(target_model)
    embed_w = embed_mod.weight.detach().contiguous()
    lm_head_w = lm_head_mod.weight.detach().contiguous()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    tcfg = getattr(target_model.config, "text_config", target_model.config)
    num_layers = int(len(layers_mod))
    num_experts = int(getattr(tcfg, "num_experts", 0))
    top_k = int(getattr(tcfg, "num_experts_per_tok", 8))

    seqs = load_stratified_sequences(
        cfg_m["comp_path"], tok, max_seq_len=max_seq_len, smoke_test=smoke_test
    )
    print(f"[{model_key}] Loaded target ({num_layers}L, {num_experts}E), seqs={len(seqs)}", flush=True)

    draft_runner = StandaloneDFlashRunner(draft_dir, dtype=embed_w.dtype)
    tap_set = set(draft_runner.target_layer_ids)

    tap_cache: Dict[int, torch.Tensor] = {}
    gate_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    hooks = []

    def make_layer_hook(l_idx: int):
        def _hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            tap_cache[l_idx] = hs.detach()
        return _hook

    def make_gate_hook(l_idx: int):
        def _hook(_mod, _inp, out):
            logits = out[0] if isinstance(out, tuple) else out
            with torch.no_grad():
                probs = torch.softmax(logits.float(), dim=-1)
                tw, ti = torch.topk(probs, top_k, dim=-1, sorted=True)
                tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
                gate_cache[l_idx] = (
                    ti.to(torch.uint8).cpu().numpy(),
                    tw.to(torch.float16).cpu().numpy(),
                    ent.to(torch.float16).cpu().numpy(),
                )
        return _hook

    for l_idx in range(num_layers):
        if l_idx in tap_set and reused_draft_npz is None:
            hooks.append(layers_mod[l_idx].register_forward_hook(make_layer_hook(l_idx)))
        if num_experts > 0 and hasattr(layers_mod[l_idx], "mlp") and hasattr(layers_mod[l_idx].mlp, "gate"):
            hooks.append(layers_mod[l_idx].mlp.gate.register_forward_hook(make_gate_hook(l_idx)))

    reused_dflash = None
    if reused_draft_npz is not None:
        reused_dflash = np.load(reused_draft_npz, allow_pickle=True)

    n_seqs = len(seqs)
    B = draft_runner.block_size
    seq_start = np.zeros(n_seqs, dtype=np.int32)
    seq_len_arr = np.zeros(n_seqs, dtype=np.int32)
    prompt_len_arr = np.zeros(n_seqs, dtype=np.int32)
    is_calib_arr = np.array([s["is_calib"] for s in seqs], dtype=bool)
    workload_arr = np.array([s["workload"] for s in seqs])
    id_arr = np.array([s["id"] for s in seqs])

    all_top8_ids: List[np.ndarray] = []
    all_top8_weights: List[np.ndarray] = []
    all_entropy: List[np.ndarray] = []
    all_tok_calib: List[np.ndarray] = []
    all_tok_comp: List[np.ndarray] = []
    all_greedy_match_rate: List[float] = []

    all_draft_probs: List[np.ndarray] = []
    all_draft_margins: List[np.ndarray] = []
    all_draft_ids: List[np.ndarray] = []
    all_true_acc16: List[np.ndarray] = []
    all_valid_anchor: List[np.ndarray] = []
    all_pred_h: List[torch.Tensor] = []

    calib_h_list: List[torch.Tensor] = []
    calib_tgt_list: List[np.ndarray] = []
    calib_wt_list: List[np.ndarray] = []

    tok_offset = 0
    try:
        for b0 in range(0, n_seqs, batch_size):
            batch = seqs[b0 : b0 + batch_size]
            bsz = len(batch)
            max_t = max(int(s["total_len"]) for s in batch)
            input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((bsz, max_t), dtype=torch.long)
            for bi, s in enumerate(batch):
                tl = int(s["total_len"])
                input_ids[bi, :tl] = torch.tensor(s["ids"], dtype=torch.long)
                attn_mask[bi, :tl] = 1

            ts = time.perf_counter()
            tap_cache.clear()
            gate_cache.clear()
            with torch.inference_mode():
                if hasattr(target_model, "model") and hasattr(target_model.model, "language_model"):
                    out_lm = target_model.model.language_model(
                        input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True
                    )
                    batch_last_h = out_lm.last_hidden_state  # [bsz, max_t, H]
                else:
                    out_lm = target_model.model(
                        input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True
                    )
                    batch_last_h = out_lm.last_hidden_state

                for bi, s in enumerate(batch):
                    si = b0 + bi
                    tlen = int(s["total_len"])
                    plen = int(s["prompt_len"])
                    seq_ids = input_ids[bi, :tlen]
                    last_h = batch_last_h[bi, :tlen]

                    target_greedy_next = torch.zeros(tlen, dtype=torch.long)
                    for a0 in range(max(0, plen - 1), tlen, 64):
                        a1 = min(tlen, a0 + 64)
                        lg = F.linear(last_h[a0:a1], lm_head_w)
                        target_greedy_next[a0:a1] = lg.argmax(dim=-1)

                    if tlen - plen >= 2:
                        m_rate = float(
                            (target_greedy_next[plen : tlen - 1] == seq_ids[plen + 1 : tlen]).float().mean().item()
                        )
                        all_greedy_match_rate.append(m_rate)

                    if num_experts > 0:
                        seq_top8 = np.zeros((tlen, num_layers, top_k), dtype=np.uint8)
                        seq_w8 = np.zeros((tlen, num_layers, top_k), dtype=np.float16)
                        seq_ent = np.zeros((tlen, num_layers), dtype=np.float16)
                        for l_idx in range(num_layers):
                            li, lw, le = gate_cache[l_idx]
                            seq_top8[:, l_idx, :] = li.reshape(bsz, max_t, top_k)[bi, :tlen]
                            seq_w8[:, l_idx, :] = lw.reshape(bsz, max_t, top_k)[bi, :tlen]
                            seq_ent[:, l_idx] = le.reshape(bsz, max_t)[bi, :tlen]
                    else:
                        seq_top8 = np.zeros((tlen, 1, 1), dtype=np.uint8)
                        seq_w8 = np.zeros((tlen, 1, 1), dtype=np.float16)
                        seq_ent = np.zeros((tlen, 1), dtype=np.float16)

                    seq_d_probs = np.zeros((tlen, B - 1), dtype=np.float16)
                    seq_d_marg = np.zeros((tlen, B - 1), dtype=np.float16)
                    seq_d_ids = np.zeros((tlen, B - 1), dtype=np.int32)
                    seq_acc16 = np.zeros(tlen, dtype=np.uint8)
                    seq_valid = np.zeros(tlen, dtype=bool)
                    seq_pred_h = torch.zeros((tlen, B, draft_runner.hidden_size), dtype=torch.bfloat16)

                    if reused_dflash is None:
                        tap_cat = torch.cat([tap_cache[l][bi, :tlen] for l in draft_runner.target_layer_ids], dim=-1)
                        anchors, pred_h = draft_runner.forward_all_anchors(seq_ids, tap_cat, embed_w, plen)
                        M_anc = int(anchors.shape[0])
                        if M_anc > 0:
                            pred_next_h = pred_h[:, 1:, :].reshape(M_anc * (B - 1), -1)
                            top1_id_flat = torch.zeros(M_anc * (B - 1), dtype=torch.int32)
                            top1_p_flat = torch.zeros(M_anc * (B - 1), dtype=torch.float16)
                            marg_flat = torch.zeros(M_anc * (B - 1), dtype=torch.float16)
                            for p0 in range(0, pred_next_h.shape[0], 128):
                                p1 = min(pred_next_h.shape[0], p0 + 128)
                                lg = F.linear(pred_next_h[p0:p1], lm_head_w).float()
                                lse = torch.logsumexp(lg, dim=-1)
                                vals, idxs = torch.topk(lg, 2, dim=-1)
                                p1_val = torch.exp(vals[:, 0] - lse)
                                p2_val = torch.exp(vals[:, 1] - lse)
                                top1_id_flat[p0:p1] = idxs[:, 0].to(torch.int32)
                                top1_p_flat[p0:p1] = p1_val.to(torch.float16)
                                marg_flat[p0:p1] = (p1_val - p2_val).to(torch.float16)

                            d_ids_mat = top1_id_flat.view(M_anc, B - 1).numpy()
                            d_p_mat = top1_p_flat.view(M_anc, B - 1).numpy()
                            d_m_mat = marg_flat.view(M_anc, B - 1).numpy()
                            tgt_g = target_greedy_next.numpy()

                            for mi, a_pos in enumerate(anchors.tolist()):
                                rem = min(B - 1, (tlen - 1) - a_pos)
                                seq_valid[a_pos] = True
                                seq_d_ids[a_pos] = d_ids_mat[mi]
                                seq_d_probs[a_pos] = d_p_mat[mi]
                                seq_d_marg[a_pos] = d_m_mat[mi]
                                acc_k = 1
                                for j in range(rem):
                                    if int(d_ids_mat[mi, j]) == int(tgt_g[a_pos + j]):
                                        acc_k += 1
                                    else:
                                        break
                                seq_acc16[a_pos] = acc_k
                                seq_pred_h[a_pos] = pred_h[mi].to(torch.bfloat16)
                    else:
                        r_st = int(reused_dflash["seq_start"][si])
                        r_ln = int(reused_dflash["seq_len"][si])
                        assert r_ln == tlen and str(reused_dflash["prompt_id"][si]) == s["id"]
                        seq_d_probs[:] = reused_dflash["draft_top1_probs"][r_st : r_st + tlen]
                        seq_d_marg[:] = reused_dflash["draft_top12_margin"][r_st : r_st + tlen]
                        seq_d_ids[:] = reused_dflash["draft_top1_ids"][r_st : r_st + tlen]
                        seq_acc16[:] = reused_dflash["true_accept_len_16"][r_st : r_st + tlen]
                        seq_valid[:] = reused_dflash["valid_anchor"][r_st : r_st + tlen]
                        seq_pred_h[:] = torch.from_numpy(reused_dflash["pred_h_cache"][r_st : r_st + tlen])

                    if s["is_calib"] and num_experts > 0:
                        a_list = np.flatnonzero(seq_valid)
                        if a_list.size > 0:
                            hs_c, tg_c, wt_c = [], [], []
                            for a_pos in a_list:
                                max_j = min(B, tlen - a_pos)
                                for j in range(max_j):
                                    hs_c.append(seq_pred_h[a_pos, j].float())
                                    tg_c.append(seq_top8[a_pos + j, list(probe_layers), :])
                                    wt_c.append(seq_w8[a_pos + j, list(probe_layers), :])
                            calib_h_list.append(torch.stack(hs_c, dim=0))
                            calib_tgt_list.append(np.asarray(tg_c, dtype=np.int64))
                            calib_wt_list.append(np.asarray(wt_c, dtype=np.float32))

                    seq_start[si] = tok_offset
                    seq_len_arr[si] = tlen
                    prompt_len_arr[si] = plen
                    all_top8_ids.append(seq_top8)
                    all_top8_weights.append(seq_w8)
                    all_entropy.append(seq_ent)
                    all_tok_calib.append(np.full(tlen, s["is_calib"], dtype=bool))
                    cm = np.zeros(tlen, dtype=bool)
                    cm[plen:] = True
                    all_tok_comp.append(cm)
                    all_draft_probs.append(seq_d_probs)
                    all_draft_margins.append(seq_d_marg)
                    all_draft_ids.append(seq_d_ids)
                    all_true_acc16.append(seq_acc16)
                    all_valid_anchor.append(seq_valid)
                    all_pred_h.append(seq_pred_h)
                    tok_offset += tlen

            dt = time.perf_counter() - ts
            print(
                f"[{model_key}] Batch {min(b0 + bsz, n_seqs)}/{n_seqs} (tok={tok_offset}) done in {dt:.1f}s "
                f"| last_acc16={float(seq_acc16[seq_valid].mean()) if seq_valid.any() else 0.0:.2f}",
                flush=True,
            )
    finally:
        for h in hooks:
            h.remove()

    top8_np = np.concatenate(all_top8_ids, axis=0)
    w8_np = np.concatenate(all_top8_weights, axis=0)
    ent_np = np.concatenate(all_entropy, axis=0)
    tok_calib_np = np.concatenate(all_tok_calib, axis=0)
    tok_comp_np = np.concatenate(all_tok_comp, axis=0)
    d_probs_np = np.concatenate(all_draft_probs, axis=0)
    d_marg_np = np.concatenate(all_draft_margins, axis=0)
    d_ids_np = np.concatenate(all_draft_ids, axis=0)
    acc16_np = np.concatenate(all_true_acc16, axis=0)
    valid_np = np.concatenate(all_valid_anchor, axis=0)
    pred_h_all = torch.cat(all_pred_h, dim=0)  # [N_tok, B, H]

    mean_acc_by_wl = {}
    for wl in sorted(set(workload_arr.tolist())):
        m_wl = np.zeros(tok_offset, dtype=bool)
        for i_s in range(n_seqs):
            if workload_arr[i_s] == wl:
                m_wl[seq_start[i_s] : seq_start[i_s] + seq_len_arr[i_s]] = True
        vals = acc16_np[valid_np & m_wl]
        if vals.size > 0:
            mean_acc_by_wl[wl] = round(float(vals.mean()), 4)

    pooled_acc = float(acc16_np[valid_np].mean()) if valid_np.any() else 0.0
    print(f"[{model_key}] Pooled true_accept_len_16={pooled_acc:.4f}, by_wl={mean_acc_by_wl}", flush=True)

    probe_summary: Dict[str, Any] = {}
    pred_w4a8 = np.zeros((tok_offset, B, len(probe_layers), top_k), dtype=np.uint8)
    pred_fp16 = np.zeros((tok_offset, B, len(probe_layers), top_k), dtype=np.uint8)

    if num_experts > 0 and calib_h_list and not smoke_test:
        cal_h = torch.cat(calib_h_list, dim=0)
        cal_t = torch.from_numpy(np.concatenate(calib_tgt_list, axis=0))
        cal_w = torch.from_numpy(np.concatenate(calib_wt_list, axis=0))
        print(f"[{model_key}] Training W4A8 4-layer linear probe on {cal_h.shape[0]} calib tokens...", flush=True)
        pred_w4a8, pred_fp16, probe_summary = train_and_eval_w4a8_probes(
            cal_h, cal_t, cal_w, pred_h_all, valid_np, top8_np, probe_layers, num_experts
        )
        # Held-out test recall of W4A8 & FP16 probe on test anchors (positions j=1..7), respecting sequence boundaries
        hits_w4, hits_fp, tot_slots = 0, 0, 0
        hits_w4_j1, hits_fp_j1, tot_slots_j1 = 0, 0, 0
        for i_s in range(n_seqs):
            if is_calib_arr[i_s]:
                continue
            s0 = int(seq_start[i_s])
            s1 = s0 + int(seq_len_arr[i_s])
            anc_local = np.flatnonzero(valid_np[s0:s1]) + s0
            for a_pos in anc_local:
                rem_j = min(8, s1 - int(a_pos))
                for j in range(1, rem_j):
                    gt_idx = int(a_pos) + j
                    for pi, pl in enumerate(probe_layers):
                        gt_s = set(int(x) for x in top8_np[gt_idx, pl])
                        hw4 = sum(1 for x in pred_w4a8[a_pos, j, pi] if int(x) in gt_s)
                        hfp = sum(1 for x in pred_fp16[a_pos, j, pi] if int(x) in gt_s)
                        hits_w4 += hw4
                        hits_fp += hfp
                        tot_slots += top_k
                        if j == 1:
                            hits_w4_j1 += hw4
                            hits_fp_j1 += hfp
                            tot_slots_j1 += top_k
        probe_summary["test_top8_recall_w4a8"] = round(hits_w4 / max(1, tot_slots), 4)
        probe_summary["test_top8_recall_fp16"] = round(hits_fp / max(1, tot_slots), 4)
        probe_summary["test_top8_recall_j1_w4a8"] = round(hits_w4_j1 / max(1, tot_slots_j1), 4)
        probe_summary["test_top8_recall_j1_fp16"] = round(hits_fp_j1 / max(1, tot_slots_j1), 4)
        probe_summary["test_eval_slots"] = int(tot_slots)
        print(
            f"[{model_key}] Held-out 4-layer probe recall (j=1..7 / j=1): "
            f"FP16={probe_summary['test_top8_recall_fp16']}/{probe_summary['test_top8_recall_j1_fp16']}, "
            f"W4A8={probe_summary['test_top8_recall_w4a8']}/{probe_summary['test_top8_recall_j1_w4a8']}",
            flush=True,
        )

    save_dict: Dict[str, Any] = {
        "top8_ids": top8_np,
        "top8_weights": w8_np,
        "router_entropy": ent_np,
        "seq_start": seq_start,
        "seq_len": seq_len_arr,
        "prompt_len": prompt_len_arr,
        "is_calib": is_calib_arr,
        "token_is_calib": tok_calib_np,
        "token_is_completion": tok_comp_np,
        "workload": workload_arr,
        "prompt_id": id_arr,
        "num_layers": np.array([num_layers], dtype=np.int32),
        "num_experts": np.array([num_experts], dtype=np.int32),
        "top_k": np.array([top_k], dtype=np.int32),
        "draft_top1_probs": d_probs_np,
        "draft_top12_margin": d_marg_np,
        "draft_top1_ids": d_ids_np,
        "true_accept_len_16": acc16_np,
        "valid_anchor": valid_np,
        "probe_layers": np.array(list(probe_layers), dtype=np.int32),
        "probe_pred_top8_w4a8": pred_w4a8,
        "probe_pred_top8_fp16": pred_fp16,
    }
    if model_key == "qwen3_8b":
        # Temporarily cache pred_h for alignment with Qwen3-30B-A3B on the exact same sequences
        save_dict["pred_h_cache"] = pred_h_all.to(torch.float16).numpy()

    if not smoke_test:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **save_dict)
        print(f"[{model_key}] Saved {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)

    del target_model
    gc.collect()

    return {
        "model_key": model_key,
        "pooled_true_acc16": round(pooled_acc, 4),
        "mean_acc16_by_workload": mean_acc_by_wl,
        "mean_greedy_match_rate": round(float(np.mean(all_greedy_match_rate)) if all_greedy_match_rate else 0.0, 4),
        "probe_summary": probe_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=320)
    args = parser.parse_args()

    if args.smoke_test:
        r = run_extraction(
            "qwen36",
            ROOT / "data/_smoke_qwen36.npz",
            threads=args.threads,
            smoke_test=True,
            max_seq_len=args.max_seq_len,
        )
        print("SMOKE RESULT:", json.dumps(r, indent=2))
        return

    s36 = run_extraction(
        "qwen36",
        ROOT / "data/real_coupled_dflash_qwen36_35b.npz",
        threads=args.threads,
        max_seq_len=args.max_seq_len,
    )
    q8_tmp = ROOT / "data/_tmp_qwen3_8b_dflash_cache.npz"
    s8 = run_extraction(
        "qwen3_8b",
        q8_tmp,
        threads=args.threads,
        max_seq_len=args.max_seq_len,
    )
    s30 = run_extraction(
        "qwen3_30b",
        ROOT / "data/real_coupled_dflash_qwen3_30b.npz",
        threads=args.threads,
        max_seq_len=args.max_seq_len,
        reused_draft_npz=q8_tmp,
    )
    if q8_tmp.exists():
        q8_tmp.unlink()

    summary = {"qwen36_35b": s36, "qwen3_8b_dflash": s8, "qwen3_30b_a3b": s30}
    out_sum = ROOT / "results/real_probe_training_summary.json"
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("ALL EXTRACTION COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

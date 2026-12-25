#!/usr/bin/env python3
"""Extract real 40-layer x 256-expert top-8 MoE routing traces on CPU only.

Strictly forbids GPU usage (CUDA_VISIBLE_DEVICES="") so active GPU workloads are untouched.
Uses real prompts + generated completions from the 2063-prompt benchmark logs.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Enforce CPU-only execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "48")
os.environ.setdefault("MKL_NUM_THREADS", "48")

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


PROMPTS_2063 = Path("./local_env")
COMPLETIONS_2063 = Path("./local_env")

MODEL_SPECS = {
    "clover35b": {
        "path": "./local_env",
        "loader": "causal_lm",
        "gate_suffix": "mlp.gate",
    },
    "qwen36_35b": {
        "path": "./local_env",
        "loader": "image_text_or_causal",
        "gate_suffix": "mlp.gate",
    },
    "qwen3_30b_a3b": {
        "path": "/data01/datasets/Qwen3-30B-A3B/hf",
        "loader": "causal_lm",
        "gate_suffix": "mlp.gate",
    },
}


def load_stratified_sequences(
    per_workload_calib: int = 8,
    per_workload_test: int = 24,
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
        by_wl[wl].append(
            {
                "id": pid,
                "workload": wl,
                "prompt_text": prompt_text,
                "completion_text": comp_text,
            }
        )

    rng = np.random.default_rng(seed)
    selected: List[Dict[str, Any]] = []
    for wl in sorted(by_wl.keys()):
        items = by_wl[wl]
        idx = np.arange(len(items))
        rng.shuffle(idx)
        need = per_workload_calib + per_workload_test
        if len(idx) < need:
            raise RuntimeError(f"Workload {wl} has only {len(idx)} items, need {need}")
        chosen = [items[i] for i in idx[:need]]
        for j, rec in enumerate(chosen):
            rec["is_calib"] = j < per_workload_calib
            selected.append(rec)
    return selected


def load_model_and_tokenizer(model_key: str):
    spec = MODEL_SPECS[model_key]
    mpath = spec["path"]
    tok = AutoTokenizer.from_pretrained(mpath, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(mpath, trust_remote_code=True)
    if spec["loader"] == "image_text_or_causal" and AutoModelForImageTextToText is not None:
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                mpath,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
            return model.eval(), tok, cfg
        except Exception:
            pass
    model = AutoModelForCausalLM.from_pretrained(
        mpath,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    return model.eval(), tok, cfg


def extract_traces(
    model_key: str,
    out_path: Path,
    per_wl_calib: int = 8,
    per_wl_test: int = 24,
    max_seq_len: int = 256,
    batch_size: int = 4,
    limit: int | None = None,
    threads: int = 48,
) -> None:
    torch.set_num_threads(threads)
    t0 = time.time()
    seqs = load_stratified_sequences(per_wl_calib, per_wl_test)
    if limit is not None:
        seqs = seqs[:limit]
    print(f"[{model_key}] Selected {len(seqs)} sequences (max_seq_len={max_seq_len}, batch_size={batch_size}, threads={threads})", flush=True)

    t_load0 = time.time()
    model, tok, cfg = load_model_and_tokenizer(model_key)
    tcfg = getattr(cfg, "text_config", cfg)
    num_layers = int(getattr(tcfg, "num_hidden_layers", 40))
    num_experts = int(getattr(tcfg, "num_experts", 256))
    top_k = int(getattr(tcfg, "num_experts_per_tok", 8))
    print(f"[{model_key}] Loaded on CPU in {time.time()-t_load0:.1f}s: layers={num_layers}, experts={num_experts}, top_k={top_k}", flush=True)

    # Tokenize keeping both prompt and completion split
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    encoded_seqs: List[Dict[str, Any]] = []
    for s in seqs:
        p_ids = tok.encode(s["prompt_text"], add_special_tokens=False)
        c_ids = tok.encode(s["completion_text"], add_special_tokens=False)
        # Ensure we always capture at least up to 128 completion tokens by trimming long prompts from left if needed
        if len(p_ids) + len(c_ids) > max_seq_len:
            keep_c = min(len(c_ids), max(max_seq_len // 2, max_seq_len - min(len(p_ids), max_seq_len // 2)))
            keep_p = max_seq_len - keep_c
            p_ids = p_ids[-keep_p:] if keep_p > 0 else []
            c_ids = c_ids[:keep_c]
        full_ids = p_ids + c_ids
        if not full_ids:
            continue
        encoded_seqs.append(
            {
                "id": s["id"],
                "workload": s["workload"],
                "is_calib": bool(s["is_calib"]),
                "ids": full_ids,
                "prompt_len": len(p_ids),
                "total_len": len(full_ids),
            }
        )

    # Identify layer gate modules (exclude mtp.*)
    gate_modules: List[Tuple[int, torch.nn.Module]] = []
    for name, mod in model.named_modules():
        if name.startswith("mtp."):
            continue
        if name.endswith("mlp.gate"):
            parts = name.split(".")
            layer_idx = None
            for idx_p, part in enumerate(parts):
                if part == "layers" and idx_p + 1 < len(parts) and parts[idx_p + 1].isdigit():
                    layer_idx = int(parts[idx_p + 1])
                    break
            if layer_idx is not None:
                gate_modules.append((layer_idx, mod))
    gate_modules.sort(key=lambda x: x[0])
    assert len(gate_modules) == num_layers, f"Expected {num_layers} gates, got {len(gate_modules)}"

    # Storage buffers
    all_top8_ids: List[np.ndarray] = []
    all_top8_weights: List[np.ndarray] = []
    all_entropy: List[np.ndarray] = []
    all_seq_idx: List[np.ndarray] = []
    all_tok_calib: List[np.ndarray] = []
    all_tok_comp: List[np.ndarray] = []

    seq_start = np.zeros(len(encoded_seqs), dtype=np.int32)
    seq_len_arr = np.zeros(len(encoded_seqs), dtype=np.int32)
    prompt_len_arr = np.zeros(len(encoded_seqs), dtype=np.int32)
    is_calib_arr = np.array([s["is_calib"] for s in encoded_seqs], dtype=bool)
    workload_arr = np.array([s["workload"] for s in encoded_seqs])
    id_arr = np.array([s["id"] for s in encoded_seqs])

    layer_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    hooks = []

    def make_hook(l_idx: int):
        def _hook(_mod, _inp, out):
            logits = out[0] if isinstance(out, tuple) else out
            # Normalize shape to [B, T, E] or [B*T, E]
            with torch.no_grad():
                probs = torch.softmax(logits.float(), dim=-1)
                top_w, top_i = torch.topk(probs, top_k, dim=-1, sorted=True)
                top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
                layer_cache[l_idx] = (
                    top_i.to(torch.uint8).cpu().numpy(),
                    top_w.to(torch.float16).cpu().numpy(),
                    ent.to(torch.float16).cpu().numpy(),
                )
        return _hook

    for l_idx, mod in gate_modules:
        hooks.append(mod.register_forward_hook(make_hook(l_idx)))

    tok_offset = 0
    try:
        for b_start in range(0, len(encoded_seqs), batch_size):
            batch = encoded_seqs[b_start : b_start + batch_size]
            max_t = max(s["total_len"] for s in batch)
            bsz = len(batch)
            input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((bsz, max_t), dtype=torch.long)
            for bi, s in enumerate(batch):
                tlen = s["total_len"]
                input_ids[bi, :tlen] = torch.tensor(s["ids"], dtype=torch.long)
                attn_mask[bi, :tlen] = 1

            layer_cache.clear()
            tb0 = time.time()
            with torch.inference_mode():
                _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            dt = time.time() - tb0

            # Unpack valid (non-pad) tokens per batch item
            for bi, s in enumerate(batch):
                g_idx = b_start + bi
                tlen = s["total_len"]
                plen = s["prompt_len"]
                seq_start[g_idx] = tok_offset
                seq_len_arr[g_idx] = tlen
                prompt_len_arr[g_idx] = plen

                per_tok_ids = np.zeros((tlen, num_layers, top_k), dtype=np.uint8)
                per_tok_w = np.zeros((tlen, num_layers, top_k), dtype=np.float16)
                per_tok_ent = np.zeros((tlen, num_layers), dtype=np.float16)

                for l_idx in range(num_layers):
                    li, lw, le = layer_cache[l_idx]
                    if li.ndim == 3:
                        per_tok_ids[:, l_idx, :] = li[bi, :tlen, :]
                        per_tok_w[:, l_idx, :] = lw[bi, :tlen, :]
                        per_tok_ent[:, l_idx] = le[bi, :tlen]
                    else:
                        # Flattened [bsz*max_t, ...]
                        li_3 = li.reshape(bsz, max_t, top_k)
                        lw_3 = lw.reshape(bsz, max_t, top_k)
                        le_2 = le.reshape(bsz, max_t)
                        per_tok_ids[:, l_idx, :] = li_3[bi, :tlen, :]
                        per_tok_w[:, l_idx, :] = lw_3[bi, :tlen, :]
                        per_tok_ent[:, l_idx] = le_2[bi, :tlen]

                all_top8_ids.append(per_tok_ids)
                all_top8_weights.append(per_tok_w)
                all_entropy.append(per_tok_ent)
                all_seq_idx.append(np.full(tlen, g_idx, dtype=np.int32))
                all_tok_calib.append(np.full(tlen, s["is_calib"], dtype=bool))
                comp_mask = np.zeros(tlen, dtype=bool)
                if plen < tlen:
                    comp_mask[plen:] = True
                all_tok_comp.append(comp_mask)
                tok_offset += tlen

            done_seqs = b_start + bsz
            print(f"[{model_key}] Batch {done_seqs}/{len(encoded_seqs)} done in {dt:.1f}s (total_tokens={tok_offset})", flush=True)
    finally:
        for h in hooks:
            h.remove()

    top8_ids_np = np.concatenate(all_top8_ids, axis=0)
    top8_w_np = np.concatenate(all_top8_weights, axis=0)
    ent_np = np.concatenate(all_entropy, axis=0)
    seq_idx_np = np.concatenate(all_seq_idx, axis=0)
    tok_calib_np = np.concatenate(all_tok_calib, axis=0)
    tok_comp_np = np.concatenate(all_tok_comp, axis=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        top8_ids=top8_ids_np,
        top8_weights=top8_w_np,
        router_entropy=ent_np,
        seq_idx=seq_idx_np,
        seq_start=seq_start,
        seq_len=seq_len_arr,
        prompt_len=prompt_len_arr,
        is_calib=is_calib_arr,
        token_is_calib=tok_calib_np,
        token_is_completion=tok_comp_np,
        workload=workload_arr,
        prompt_id=id_arr,
        model_key=np.array([model_key]),
        num_layers=np.array([num_layers], dtype=np.int32),
        num_experts=np.array([num_experts], dtype=np.int32),
        top_k=np.array([top_k], dtype=np.int32),
    )
    print(f"[{model_key}] Saved {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB), tokens={top8_ids_np.shape[0]}, elapsed={time.time()-t0:.1f}s", flush=True)

    del model
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_SPECS.keys()), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-wl-calib", type=int, default=8)
    parser.add_argument("--per-wl-test", type=int, default=24)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threads", type=int, default=48)
    args = parser.parse_args()

    extract_traces(
        model_key=args.model,
        out_path=args.out,
        per_wl_calib=args.per_wl_calib,
        per_wl_test=args.per_wl_test,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        limit=args.limit,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()

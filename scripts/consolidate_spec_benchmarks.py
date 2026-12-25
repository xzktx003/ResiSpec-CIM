#!/usr/bin/env python3
"""Consolidate verified GPU speculative-decoding benchmark logs into data/consolidated_spec_benchmarks.json."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Any, Dict

BASE = Path("./local_env")
QWEN4_DFLASH2_DIR = Path("./local_env")
QWEN4_MTP3_DIR = Path("./local_env")
QWEN4_MTP7_DIR = Path("./local_env")
QWEN36_DFLASH_CFG = Path("./local_env")
OUT_PATH = (Path(__file__).resolve().parents[1] / "data/consolidated_spec_benchmarks.json")


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_jsonl_summary(path: Path) -> Dict[str, Any]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    total_verify = sum(int(r["verify_steps"]) for r in rows)
    total_proposed = sum(int(r["proposed_drafts"]) for r in rows)
    total_accepted = sum(int(r["accepted_drafts"]) for r in rows)
    total_completion = sum(int(r["completion_tokens"]) for r in rows)
    total_elapsed = sum(float(r["elapsed_s"]) for r in rows)
    hist_len = max(len(r.get("accepted_hist", [])) for r in rows)
    hist = [0] * hist_len
    for r in rows:
        for i, v in enumerate(r.get("accepted_hist", [])):
            hist[i] += int(v)
    return {
        "n": len(rows),
        "verify_steps": total_verify,
        "proposed_drafts": total_proposed,
        "accepted_drafts": total_accepted,
        "completion_tokens": total_completion,
        "elapsed_s": round(total_elapsed, 4),
        "agg_tps": round(total_completion / total_elapsed, 4) if total_elapsed > 0 else 0.0,
        "block_accept_length_micro": (total_verify + total_accepted) / total_verify if total_verify > 0 else 0.0,
        "draft_accept_rate_micro": total_accepted / total_proposed if total_proposed > 0 else 0.0,
        "accepted_hist": hist,
        "source_path": str(path),
    }


def main() -> None:
    dflash2_cmp = _load_json(QWEN4_DFLASH2_DIR / "dflash2_acceptance_comparison.json")
    mtp3_cmp = _load_json(QWEN4_MTP3_DIR / "mtp_acceptance_comparison.json")
    mtp7_cmp = _load_json(QWEN4_MTP7_DIR / "mtp7_acceptance_comparison.json")

    qwen4_paired = {
        "protocol": "Qwen4-35B-A3B, 256 paired prompts (gsm8k/math_500/humaneval/realworldqa x 64), greedy T=0.0",
        "dflash2_k7": {
            "comparison": dflash2_cmp,
            "bf16_jsonl_summary": _load_jsonl_summary(QWEN4_DFLASH2_DIR / "bf16_dflash2.jsonl"),
            "moonnx_rtn_jsonl_summary": _load_jsonl_summary(QWEN4_DFLASH2_DIR / "moonnx_rtn_dflash2.jsonl"),
        },
        "mtp_k3": {
            "comparison": mtp3_cmp,
            "bf16_jsonl_summary": _load_jsonl_summary(QWEN4_MTP3_DIR / "bf16_mtp.jsonl"),
            "moonnx_rtn_jsonl_summary": _load_jsonl_summary(QWEN4_MTP3_DIR / "moonnx_rtn_mtp.jsonl"),
        },
        "mtp_k7": {
            "comparison": mtp7_cmp,
            "bf16_jsonl_summary": _load_jsonl_summary(QWEN4_MTP7_DIR / "bf16_mtp7.jsonl"),
            "moonnx_rtn_jsonl_summary": _load_jsonl_summary(QWEN4_MTP7_DIR / "moonnx_rtn_mtp7.jsonl"),
        },
    }

    clover_2063: Dict[str, Any] = {"exact": {}, "threshold_0.6": {}}
    for sub, key in [("bw2063_clover_exact", "exact"), ("bw2063_clover_thr", "threshold_0.6")]:
        sub_dir = BASE / "paper_blackwell_2063" / sub
        for p in sorted(sub_dir.glob("*.json")):
            if p.name.endswith("_stats.json"):
                continue
            d = _load_json(p)
            stats_p = sub_dir / p.name.replace(".json", "_stats.json")
            stats = _load_json(stats_p) if stats_p.exists() else {}
            arm_id = p.stem
            clover_2063[key][arm_id] = {
                "name": d.get("name"),
                "mode": d.get("mode"),
                "block_size": d.get("block_size"),
                "accept_rule": d.get("accept_rule"),
                "accept_delta": d.get("accept_delta"),
                "gpu_name": d.get("gpu_name"),
                "summary": d.get("summary"),
                "per_action": stats.get("per_action", {}),
                "total_rounds": stats.get("total_rounds"),
                "source_path": str(p),
            }

    hw_probes = {}
    for p in sorted((BASE / "paper_a100_probes").glob("hw_probe_*.json")):
        hw_probes[p.stem] = _load_json(p)
    moe_probe_path = BASE / "moe_expert_probe.json"
    if moe_probe_path.exists():
        hw_probes["blackwell_clover_moe_expert_probe"] = _load_json(moe_probe_path)

    prism_audit = _load_json(BASE / "paper_blackwell_2063" / "prism_v2_2063_complete_audit.json")

    q36_df_path = BASE / "paper_a100_main" / "qwen36_dflash_base_w16.json"
    q36_df_raw = _load_json(q36_df_path)
    q36_df_cfg = _load_json(QWEN36_DFLASH_CFG) if QWEN36_DFLASH_CFG.exists() else {}
    q36_df_b16 = {
        "name": q36_df_raw.get("name"),
        "model_key": q36_df_raw.get("model_key"),
        "gpu_name": q36_df_raw.get("gpu_name"),
        "mode": q36_df_raw.get("mode"),
        "block_size": q36_df_raw.get("block_size"),
        "accept_rule": q36_df_raw.get("accept_rule"),
        "summary": q36_df_raw.get("summary"),
        "draft_config": q36_df_cfg,
        "source_path": str(q36_df_path),
    }

    q3_8b_df_path = BASE / "paper_blackwell_2063" / "bw2063_qwen8b" / "qwen3_8b_2063_base_w16.json"
    q3_8b_df_raw = _load_json(q3_8b_df_path)
    q3_df_b16_2063 = {
        "name": q3_8b_df_raw.get("name"),
        "model_key": q3_8b_df_raw.get("model_key"),
        "gpu_name": q3_8b_df_raw.get("gpu_name"),
        "block_size": q3_8b_df_raw.get("block_size"),
        "accept_rule": q3_8b_df_raw.get("accept_rule"),
        "accept_delta": q3_8b_df_raw.get("accept_delta"),
        "summary": q3_8b_df_raw.get("summary"),
        "source_path": str(q3_8b_df_path),
    }

    out = {
        "qwen4_35b_256_paired": qwen4_paired,
        "clover_35b_2063": clover_2063,
        "qwen36_dflash_b16_a100": q36_df_b16,
        "qwen3_dflash_b16_2063": q3_df_b16_2063,
        "hardware_probes": hw_probes,
        "prism_2063_audit_oracles": prism_audit.get("oracles", {}),
        "prism_2063_paired_ci": prism_audit.get("paired_ci", {}),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(f"Wrote {OUT_PATH} ({os.path.getsize(OUT_PATH)} bytes)")


if __name__ == "__main__":
    main()

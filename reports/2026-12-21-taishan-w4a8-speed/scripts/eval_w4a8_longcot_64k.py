#!/usr/bin/env python3
"""All-in-one W4A8 Long-CoT Think High Evaluator (Single 64K Container):
  Stage 1: gpqa_think_64k (25 truncated GPQA items from 24K run -> 64K budget)
  Stage 2: hmmt_think_32k (all 33 HMMT Feb 2026 items -> 32K budget, matching W8A8 round-1)
  Stage 3: hmmt_think_64k (auto-detected truncated items from Stage 2 -> 64K budget)

Uses exact same encoding_dsv4.py, seed_base=20261220, temp=1.0, top_p=1.0 as 2026-12-20 W8A8 baseline.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import eval_think_high as base

GPQA_TRUNC_25 = [12, 27, 31, 32, 45, 47, 48, 64, 68, 79, 81, 85, 88, 94, 102, 115, 118, 120, 126, 127, 130, 145, 147, 162, 185]


def main():
    out_dir = Path(sys.argv[1])
    container_name = sys.argv[2]
    ctx_limit = 67584
    max_64k = 65536
    hmmt_jsonl = out_dir / "hmmt_feb_2026.jsonl"

    orig_http = base.http_json

    def http_json_64k(path: str, payload: dict | None = None, timeout: int = 14400) -> dict:
        return orig_http(path, payload, timeout=max(timeout, 14400))

    base.http_json = http_json_64k

    startup_s = base.wait_server_ready(container_name, timeout_s=900)
    idle_hbm = base.get_npu_hbm()
    print(f"[LONGCOT-64K READY] startup={startup_s}s idle_hbm={idle_hbm}", flush=True)

    w_toks = base.tokenize_prompt("What is 2+2?", "thinking")
    w_resp = base.http_json("/generate", {
        "input_ids": w_toks,
        "sampling_params": {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 128, "skip_special_tokens": False, "sampling_seed": 1},
    }, timeout=300)
    print(f"[LONGCOT-64K WARMUP OK] tokens={w_resp.get('meta_info', {}).get('completion_tokens')} has_think_end={'</think>' in w_resp.get('text', '')}", flush=True)

    stage_summaries = {}

    # Stage 1: GPQA 25 truncated items -> 64K
    gpqa_set = set(GPQA_TRUNC_25)
    all_gpqa = base.build_gpqa_items("thinking", max_new_tokens=max_64k)
    gpqa_items = [it for it in all_gpqa if it["idx"] in gpqa_set]
    for it in gpqa_items:
        it["max_new_tokens"] = min(max_64k, ctx_limit - int(it["prompt_tokens"]) - 16)
    assert len(gpqa_items) == len(GPQA_TRUNC_25)
    stage_summaries["gpqa_think_64k"] = base.run_stage(
        out_dir, "gpqa_think_64k", gpqa_items, concurrency=8, temperature=1.0, top_p=1.0, seed_base=20261220
    )

    # Stage 2: HMMT 33 items -> 32K (exact match to 12-20 W8A8 round-1)
    hmmt_32k_items = base.build_hmmt_items(hmmt_jsonl, "thinking", max_new_tokens=32768)
    stage_summaries["hmmt_think"] = base.run_stage(
        out_dir, "hmmt_think", hmmt_32k_items, concurrency=8, temperature=1.0, top_p=1.0, seed_base=20261220
    )

    # Stage 3: Auto-rerun any 32K-truncated HMMT items at 64K
    hmmt_recs = [
        json.loads(line)
        for line in (out_dir / "hmmt_think-records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hmmt_trunc_ids = sorted([r["idx"] for r in hmmt_recs if r.get("finish_reason") == "length"])
    print(f"[LONGCOT-64K] HMMT 32K truncated count={len(hmmt_trunc_ids)} indices={hmmt_trunc_ids}", flush=True)
    if hmmt_trunc_ids:
        tset = set(hmmt_trunc_ids)
        all_hmmt64 = base.build_hmmt_items(hmmt_jsonl, "thinking", max_new_tokens=max_64k)
        h64_items = [it for it in all_hmmt64 if it["idx"] in tset]
        for it in h64_items:
            it["max_new_tokens"] = min(max_64k, ctx_limit - int(it["prompt_tokens"]) - 16)
        stage_summaries["hmmt_think_64k"] = base.run_stage(
            out_dir, "hmmt_think_64k", h64_items, concurrency=8, temperature=1.0, top_p=1.0, seed_base=20261220
        )

    final = {
        "passed": True,
        "startup_seconds": startup_s,
        "idle_hbm": idle_hbm,
        "gpqa_truncated_25": GPQA_TRUNC_25,
        "hmmt_32k_truncated": hmmt_trunc_ids,
        "stages": stage_summaries,
    }
    base.write_json(out_dir / "eval-summary.json", final)
    print("[ALL LONGCOT-64K STAGES COMPLETE]", flush=True)


if __name__ == "__main__":
    main()

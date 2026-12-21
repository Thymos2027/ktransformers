"""Remote 64K-budget rerun evaluator for the exact 37 truncated items (9 HMMT + 28 GPQA).

Uses identical prompt templates, identical GPQA option shuffle seeds (20261220 + idx),
identical sampling parameters (temperature=1.0, top_p=1.0, sampling_seed=20261220 + idx),
and max_new_tokens=65536 (with server context_length=67584 and HTTP timeout=14400s).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import eval_think_high as base


def main():
    out_dir = Path(sys.argv[1])
    container_name = sys.argv[2]
    stages_arg = sys.argv[3]
    stages = [s.strip() for s in stages_arg.split(",") if s.strip()]

    manifest = json.loads((out_dir / "truncated_37_manifest.json").read_text(encoding="utf-8"))
    hmmt_set = set(manifest["hmmt_truncated_indices"])
    gpqa_set = set(manifest["gpqa_truncated_indices"])
    max_new = int(manifest["max_new_tokens"])
    hmmt_jsonl = out_dir / "hmmt_feb_2026.jsonl"

    # Bump HTTP socket timeout to 4 hours (65536 tokens @ ~6 tok/s/req = ~3 hours)
    orig_http = base.http_json

    def http_json_64k(path: str, payload: dict | None = None, timeout: int = 14400) -> dict:
        return orig_http(path, payload, timeout=max(timeout, 14400))

    base.http_json = http_json_64k

    startup_s = base.wait_server_ready(container_name, timeout_s=900)
    idle_hbm = base.get_npu_hbm()
    print(f"[64K SERVER READY] startup={startup_s}s idle_hbm={idle_hbm}", flush=True)

    w_toks = base.tokenize_prompt("What is 2+2?", "thinking")
    w_resp = base.http_json("/generate", {
        "input_ids": w_toks,
        "sampling_params": {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 128, "skip_special_tokens": False, "sampling_seed": 1},
    }, timeout=300)
    print(f"[64K WARMUP OK] tokens={w_resp.get('meta_info', {}).get('completion_tokens')} has_think_end={'</think>' in w_resp.get('text', '')}", flush=True)

    ctx_limit = int(manifest.get("context_length", 67584))
    stage_summaries = {}
    for st in stages:
        if st == "hmmt_think_64k":
            all_items = base.build_hmmt_items(hmmt_jsonl, "thinking", max_new_tokens=max_new)
            items = [it for it in all_items if it["idx"] in hmmt_set]
            for it in items:
                it["max_new_tokens"] = min(max_new, ctx_limit - int(it["prompt_tokens"]) - 16)
            assert len(items) == len(hmmt_set), f"Expected {len(hmmt_set)} HMMT items, got {len(items)}"
            stage_summaries[st] = base.run_stage(out_dir, st, items, concurrency=8, temperature=1.0, top_p=1.0, seed_base=20261220)
        elif st == "gpqa_think_64k":
            all_items = base.build_gpqa_items("thinking", max_new_tokens=max_new)
            items = [it for it in all_items if it["idx"] in gpqa_set]
            for it in items:
                it["max_new_tokens"] = min(max_new, ctx_limit - int(it["prompt_tokens"]) - 16)
            assert len(items) == len(gpqa_set), f"Expected {len(gpqa_set)} GPQA items, got {len(items)}"
            stage_summaries[st] = base.run_stage(out_dir, st, items, concurrency=8, temperature=1.0, top_p=1.0, seed_base=20261220)
        else:
            raise ValueError(f"Unknown 64K rerun stage: {st}")

    final = {
        "passed": True,
        "startup_seconds": startup_s,
        "idle_hbm": idle_hbm,
        "max_new_tokens": max_new,
        "stages": stage_summaries,
    }
    base.write_json(out_dir / "eval-summary.json", final)
    print("[ALL 64K RERUN STAGES COMPLETE]", flush=True)


if __name__ == "__main__":
    main()

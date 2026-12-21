#!/usr/bin/env python3
"""Collect unbiased general routing frequency profile (zero overlap with GPQA/HMMT)."""

import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def load_calib_prompts(max_per_src: int = 40) -> list[str]:
    prompts: list[str] = []
    # 1. ModelSlim official mix_calib.jsonl (48 diverse prompts)
    mc = Path("/data/deploy/dsv4-4bit-resident-20261220/mix_calib.jsonl")
    if mc.is_file():
        for line in mc.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = obj.get("inputs_pretokenized") or obj.get("text") or obj.get("prompt") or ""
            if txt:
                prompts.append(txt[:2000])
    # 2. GSM8K math
    gsm = Path("/data/ascendbench-datasets/gsm8k/main-740312ad/test.jsonl")
    if gsm.is_file():
        for i, line in enumerate(gsm.read_text(encoding="utf-8").splitlines()):
            if i >= max_per_src:
                break
            obj = json.loads(line)
            prompts.append(f"Solve step by step:\n{obj['question']}")
    # 3. MBPP coding
    mbpp = Path("/data/ascendbench-datasets/mbpp/sanitized-4bb6404f/test.jsonl")
    if mbpp.is_file():
        for i, line in enumerate(mbpp.read_text(encoding="utf-8").splitlines()):
            if i >= max_per_src:
                break
            obj = json.loads(line)
            prompts.append(f"Write a clean Python function:\n{obj.get('prompt') or obj.get('text', '')}")
    # 4. Alpaca general reasoning/prose
    alp = Path("/data/ascendbench-datasets/alpaca/default-dce01c9b/train.jsonl")
    if alp.is_file():
        for i, line in enumerate(alp.read_text(encoding="utf-8").splitlines()):
            if i >= max_per_src:
                break
            obj = json.loads(line)
            inst = obj.get("instruction", "")
            inp = obj.get("input", "")
            prompts.append(f"{inst}\n{inp}".strip())
    return prompts


def send_one(url: str, prompt: str, max_tokens: int) -> int:
    payload = json.dumps({
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return int(data.get("usage", {}).get("completion_tokens", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18084")
    ap.add_argument("--max-per-src", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()

    prompts = load_calib_prompts(args.max_per_src)
    print(f"[COLLECT-FREQ] Loaded {len(prompts)} unbiased prompts (mix_calib+gsm8k+mbpp+alpaca), c={args.concurrency}, max_tok={args.max_tokens}", flush=True)
    t0 = time.perf_counter()
    tot_tok = 0
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(send_one, args.url, p, args.max_tokens) for p in prompts]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                tot_tok += fut.result()
                ok += 1
            except Exception as exc:
                print(f"  [WARN] req failed: {exc}", flush=True)
            if i % 24 == 0 or i == len(prompts):
                dt = time.perf_counter() - t0
                print(f"  progress {i}/{len(prompts)} ok={ok} gen_tok={tot_tok} elapsed={dt:.1f}s ({tot_tok/max(1e-6,dt):.1f} tok/s)", flush=True)
    # Trigger one short prefill at the end to guarantee flush on layer 42!
    for _ in range(6):
        send_one(args.url, "Summarize in 5 words: fast inference.", 8)
    print(f"[COLLECT-FREQ] Done! ok={ok}/{len(prompts)} total_gen_tok={tot_tok} wall={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()


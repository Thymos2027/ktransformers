#!/usr/bin/env python3
"""Apples-to-apples TP2 Decode throughput + deterministic quality smoke benchmark."""

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request
from pathlib import Path

SANITY_PROMPTS = [
    ("math_1", "Compute 37 * 43 + 19. Give only the final integer.", "1610"),
    ("math_2", "What is the derivative of x^4 - 3x^2 + 5x at x = 2? Give only the final integer.", "25"),
    ("math_3", "Solve for x: 3x + 7 = 28. Give only the final integer.", "7"),
    ("code_1", "In Python, what does len('deepseek_v4') evaluate to? Give only the integer.", "11"),
    ("logic_1", "If all A are B and all B are C, are all A necessarily C? Answer Yes or No.", "Yes"),
    ("fact_1", "What is the chemical symbol for Gold? Answer with the symbol only.", "Au"),
]


def post_chat(url: str, prompt: str, max_tokens: int, temperature: float = 0.0, timeout: int = 300) -> dict:
    payload = json.dumps({
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    n_tok = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            delta = obj["choices"][0].get("delta", {})
            txt = delta.get("content") or delta.get("reasoning_content") or ""
            if txt:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks.append(txt)
                n_tok += 1
    t1 = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t1 - t0)
    dec_wall = max(1e-6, (t1 - t_first)) if t_first is not None else max(1e-6, t1 - t0)
    tpot_ms = (dec_wall / max(1, n_tok - 1)) * 1000.0 if n_tok > 1 else 0.0
    return {
        "text": "".join(chunks),
        "n_tok": n_tok,
        "ttft_s": ttft,
        "e2e_s": t1 - t0,
        "tpot_ms": tpot_ms,
        "dec_tps": (max(1, n_tok - 1) / dec_wall) if n_tok > 1 else 0.0,
    }


def make_prompt(approx_tokens: int) -> str:
    unit = "Analyze the performance tradeoffs between memory bandwidth, tensor parallelism, and MoE routing sparsity in modern LLM serving systems. "
    reps = max(1, approx_tokens // 22)
    return (unit * reps) + "\nSummarize the three main engineering conclusions in clear numbered paragraphs."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18084")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    # Warmup
    _ = post_chat(args.url, "Hello", max_tokens=16)

    # 1. Deterministic sanity checks
    sanity = []
    for sid, prompt, expected in SANITY_PROMPTS:
        res = post_chat(args.url, prompt, max_tokens=128, temperature=0.0)
        ok = expected.lower() in res["text"].lower()
        sanity.append({"id": sid, "expected": expected, "ok": ok, "n_tok": res["n_tok"], "text": res["text"][:200]})
        print(f"  [SANITY {sid}] ok={ok} n_tok={res['n_tok']} text={res['text'][:80]!r}", flush=True)

    # 2. Throughput waves matching dual-4way-matrix
    waves = []
    for in_len in (384, 1024):
        prompt = make_prompt(in_len)
        for bs in (1, 2, 4, 8):
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
                futs = [ex.submit(post_chat, args.url, prompt, 128, 0.0) for _ in range(bs)]
                results = [f.result() for f in futs]
            wall = time.perf_counter() - t0
            ttft_med = statistics.median(r["ttft_s"] for r in results)
            tpot_med = statistics.median(r["tpot_ms"] for r in results)
            dec_med = statistics.median(r["dec_tps"] for r in results)
            agg_tps = sum(r["dec_tps"] for r in results)
            rec = {
                "tag": f"in{in_len}_b{bs}_out128",
                "in_len": in_len,
                "bs": bs,
                "wave_wall_s": round(wall, 3),
                "ttft_med_s": round(ttft_med, 3),
                "tpot_med_ms": round(tpot_med, 2),
                "per_req_dec_med_tps": round(dec_med, 2),
                "agg_dec_tps": round(agg_tps, 2),
            }
            waves.append(rec)
            print(
                f"  [{args.arm} {rec['tag']:18s}] ttft={rec['ttft_med_s']:5.2f}s "
                f"tpot={rec['tpot_med_ms']:6.2f}ms dec={rec['per_req_dec_med_tps']:5.2f} "
                f"agg={rec['agg_dec_tps']:6.2f}",
                flush=True,
            )

    out = {"arm": args.arm, "sanity_pass": sum(x["ok"] for x in sanity), "sanity_total": len(sanity), "sanity": sanity, "waves": waves}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[BENCH] Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()


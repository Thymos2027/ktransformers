#!/usr/bin/env python3
"""Apples-to-apples TP2 W4A8 Speed + Thermal Telemetry + Deterministic Quality Benchmark.

Matches bench_4bit_tp2.py waves (in384/in1024 x b1/b2/b4/b8 x out128) plus long steady waves
(in1024/in4096 x b1 x out512) and optional B=4 long wave (in1024 x b4 x out256).
"""

import argparse
import concurrent.futures
import json
import re
import statistics
import subprocess
import threading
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


class ThermalMonitor:
    def __init__(self, interval_s: float = 3.0):
        self.interval_s = interval_s
        self.stop_ev = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_ev.set()
        self.thread.join(timeout=5.0)

    def _run(self):
        pat_top = re.compile(r"\|\s*(\d+)\s+910B4-1\s+\|\s+OK\s+\|\s+([\d.]+)\s+(\d+)")
        pat_hbm = re.compile(r"0000:[^\s]+\s+\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)")
        while not self.stop_ev.is_set():
            try:
                out = subprocess.check_output(["npu-smi", "info"], text=True, timeout=5)
                lines = out.splitlines()
                rec = {"ts": round(time.time(), 1), "npus": {}}
                cur_id = None
                for ln in lines:
                    m1 = pat_top.search(ln)
                    if m1:
                        cur_id = m1.group(1)
                        rec["npus"][cur_id] = {"power_w": float(m1.group(2)), "temp_c": int(m1.group(3))}
                        continue
                    if cur_id is not None:
                        m2 = pat_hbm.search(ln)
                        if m2:
                            rec["npus"][cur_id]["aicore_pct"] = int(m2.group(1))
                            rec["npus"][cur_id]["hbm_mib"] = int(m2.group(2))
                            cur_id = None
                if rec["npus"]:
                    self.samples.append(rec)
            except Exception:
                pass
            self.stop_ev.wait(self.interval_s)

    def summary(self) -> dict:
        out = {"n_samples": len(self.samples)}
        for nid in ("2", "5"):
            temps = [s["npus"][nid]["temp_c"] for s in self.samples if nid in s["npus"]]
            hbms = [s["npus"][nid]["hbm_mib"] for s in self.samples if nid in s["npus"] and "hbm_mib" in s["npus"][nid]]
            pwrs = [s["npus"][nid]["power_w"] for s in self.samples if nid in s["npus"]]
            if temps:
                out[f"npu{nid}_max_temp_c"] = max(temps)
                out[f"npu{nid}_max_hbm_mib"] = max(hbms) if hbms else None
                out[f"npu{nid}_max_power_w"] = max(pwrs) if pwrs else None
        return out


def post_chat(
    url: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    ignore_eos: bool = False,
    timeout: int = 300,
) -> dict:
    body_obj = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        body_obj["ignore_eos"] = True
    payload = json.dumps(body_obj).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    n_events = 0
    usage_comp = None
    usage_prompt = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage_comp = obj["usage"].get("completion_tokens", usage_comp)
                usage_prompt = obj["usage"].get("prompt_tokens", usage_prompt)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {})
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)
                    n_events += 1
    t1 = time.perf_counter()
    n_tok = int(usage_comp) if usage_comp else n_events
    ttft = (t_first - t0) if t_first is not None else (t1 - t0)
    dec_wall = max(1e-6, (t1 - t_first)) if t_first is not None else max(1e-6, t1 - t0)
    tpot_ms = (dec_wall / max(1, n_tok - 1)) * 1000.0 if n_tok > 1 else 0.0
    return {
        "text": "".join(chunks),
        "n_tok": n_tok,
        "n_events": n_events,
        "prompt_tokens": usage_prompt,
        "t0": t0,
        "t_first": t_first or t1,
        "t1": t1,
        "ttft_s": ttft,
        "e2e_s": t1 - t0,
        "tpot_ms": tpot_ms,
        "dec_tps": (max(1, n_tok - 1) / dec_wall) if n_tok > 1 else 0.0,
    }


def make_prompt(approx_tokens: int, variant: int = 0) -> str:
    unit = (
        "Analyze the performance tradeoffs between memory bandwidth, tensor parallelism, "
        "and MoE routing sparsity in modern LLM serving systems. "
    )
    reps = max(1, approx_tokens // 22)
    return (
        f"[Request #{variant}] "
        + (unit * reps)
        + "\nSummarize the three main engineering conclusions in clear numbered paragraphs."
    )


def run_wave(url: str, tag: str, in_len: int, bs: int, out_len: int, ignore_eos: bool = False) -> dict:
    prompts = [make_prompt(in_len, i) for i in range(bs)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        futs = [ex.submit(post_chat, url, p, out_len, 0.0, ignore_eos) for p in prompts]
        results = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    ttft_med = statistics.median(r["ttft_s"] for r in results)
    ttft_max = max(r["ttft_s"] for r in results)
    tpot_med = statistics.median(r["tpot_ms"] for r in results)
    dec_med = statistics.median(r["dec_tps"] for r in results)
    sum_dec_tps = sum(r["dec_tps"] for r in results)
    tot_tok = sum(r["n_tok"] for r in results)
    first_tok_t = min(r["t_first"] for r in results)
    last_tok_t = max(r["t1"] for r in results)
    win_agg_dec = max(1, tot_tok - bs) / max(1e-6, last_tok_t - first_tok_t)
    e2e_tps = tot_tok / max(1e-6, wall)
    rec = {
        "tag": tag,
        "in_len": in_len,
        "bs": bs,
        "out_len": out_len,
        "tot_tok": tot_tok,
        "prompt_tokens_med": int(statistics.median([r["prompt_tokens"] or 0 for r in results])),
        "wave_wall_s": round(wall, 3),
        "ttft_med_s": round(ttft_med, 3),
        "ttft_max_s": round(ttft_max, 3),
        "tpot_med_ms": round(tpot_med, 2),
        "per_req_dec_med_tps": round(dec_med, 2),
        "agg_dec_tps": round(sum_dec_tps, 2),
        "win_agg_dec_tps": round(win_agg_dec, 2),
        "e2e_tps": round(e2e_tps, 2),
    }
    print(
        f"  [{tag:20s}] ttft={rec['ttft_med_s']:5.2f}s (max {rec['ttft_max_s']:5.2f}s) "
        f"tpot={rec['tpot_med_ms']:6.2f}ms dec={rec['per_req_dec_med_tps']:5.2f} "
        f"agg={rec['agg_dec_tps']:6.2f} win_agg={rec['win_agg_dec_tps']:6.2f} e2e={rec['e2e_tps']:6.2f}",
        flush=True,
    )
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18086")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--batch-sizes", default="1,2,4,8")
    ap.add_argument("--skip-long", action="store_true")
    args = ap.parse_args()

    bs_list = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    mon = ThermalMonitor(interval_s=3.0)
    mon.start()
    try:
        # Warmup (short + streaming)
        _ = post_chat(args.url, "Hello", max_tokens=16)
        _ = post_chat(args.url, make_prompt(1024, 99), max_tokens=16)

        # 1. Deterministic sanity checks
        sanity = []
        for sid, prompt, expected in SANITY_PROMPTS:
            res = post_chat(args.url, prompt, max_tokens=128, temperature=0.0)
            ok = expected.lower() in res["text"].lower()
            sanity.append({
                "id": sid, "expected": expected, "ok": ok,
                "n_tok": res["n_tok"], "text": res["text"][:200],
            })
            print(f"  [SANITY {sid}] ok={ok} n_tok={res['n_tok']} text={res['text'][:80]!r}", flush=True)

        # 2. Throughput waves matching bench_4bit_tp2.py
        # Run r0 (warms both prefill shape & 512-tok compression compile) then formal steady r1
        waves = []
        for in_len in (384, 1024):
            for bs in bs_list:
                r0 = run_wave(args.url, f"r0_in{in_len}_b{bs}_out128", in_len, bs, 128, ignore_eos=True)
                r1 = run_wave(args.url, f"in{in_len}_b{bs}_out128", in_len, bs, 128, ignore_eos=True)
                r1["r0_ttft_med_s"] = r0["ttft_med_s"]
                r1["r0_agg_dec_tps"] = r0["agg_dec_tps"]
                waves.append(r1)

        # 3. Long steady decode waves
        if not args.skip_long:
            waves.append(run_wave(args.url, "in1024_b1_out512", 1024, 1, 512, ignore_eos=True))
            _ = run_wave(args.url, "warmup_in4096_b1", 4096, 1, 16, ignore_eos=True)
            waves.append(run_wave(args.url, "in4096_b1_out512", 4096, 1, 512, ignore_eos=True))
            if 4 in bs_list:
                waves.append(run_wave(args.url, "in1024_b4_out256", 1024, 4, 256, ignore_eos=True))
            if 8 in bs_list:
                waves.append(run_wave(args.url, "in1024_b8_out256", 1024, 8, 256, ignore_eos=True))
    finally:
        mon.stop()

    out = {
        "arm": args.arm,
        "sanity_pass": sum(x["ok"] for x in sanity),
        "sanity_total": len(sanity),
        "sanity": sanity,
        "waves": waves,
        "thermal": mon.summary(),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[BENCH] Saved {args.out_json} thermal={out['thermal']}", flush=True)


if __name__ == "__main__":
    main()

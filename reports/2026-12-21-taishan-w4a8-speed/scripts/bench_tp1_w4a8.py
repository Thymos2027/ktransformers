#!/usr/bin/env python3
"""Single-Card (TP=1, NPU 2) W4A8-SSZ Benchmark:
  1. 6 deterministic sanity checks
  2. B=1/2/4/8 concurrency waves (in384 & in1024 -> out128)
  3. 32K long-context capacity & headroom test (in31540 -> out256) with 3s NPU HBM/temp telemetry
     directly comparable against historical TP1 W8A8 K=28 (which had only 26 MiB HBM headroom left!).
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
    def __init__(self, interval_s=3.0):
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
                rec = {"ts": round(time.time(), 1), "npus": {}}
                cur = None
                for ln in out.splitlines():
                    m1 = pat_top.search(ln)
                    if m1:
                        cur = m1.group(1)
                        rec["npus"][cur] = {"power_w": float(m1.group(2)), "temp_c": int(m1.group(3))}
                        continue
                    if cur is not None:
                        m2 = pat_hbm.search(ln)
                        if m2:
                            rec["npus"][cur]["aicore_pct"] = int(m2.group(1))
                            rec["npus"][cur]["hbm_mib"] = int(m2.group(2))
                            cur = None
                if rec["npus"]:
                    self.samples.append(rec)
            except Exception:
                pass
            self.stop_ev.wait(self.interval_s)

    def summary(self):
        out = {"n_samples": len(self.samples)}
        for nid in ("2", "5"):
            temps = [s["npus"][nid]["temp_c"] for s in self.samples if nid in s["npus"]]
            hbms = [s["npus"][nid]["hbm_mib"] for s in self.samples if nid in s["npus"] and "hbm_mib" in s["npus"][nid]]
            if temps:
                out[f"npu{nid}_max_temp_c"] = max(temps)
                out[f"npu{nid}_max_hbm_mib"] = max(hbms) if hbms else None
                if hbms:
                    out[f"npu{nid}_min_free_mib"] = 65536 - max(hbms)
        return out


def post_chat(url, prompt, max_tokens, ignore_eos=False, timeout=600):
    body_obj = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        body_obj["ignore_eos"] = True
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body_obj).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    n_ev = 0
    u_comp = None
    u_prompt = None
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
                u_comp = obj["usage"].get("completion_tokens", u_comp)
                u_prompt = obj["usage"].get("prompt_tokens", u_prompt)
            choices = obj.get("choices") or []
            if choices:
                txt = choices[0].get("delta", {}).get("content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)
                    n_ev += 1
    t1 = time.perf_counter()
    n_tok = int(u_comp) if u_comp else n_ev
    ttft = (t_first - t0) if t_first else (t1 - t0)
    dec_wall = max(1e-6, (t1 - t_first)) if t_first else max(1e-6, t1 - t0)
    tpot_ms = (dec_wall / max(1, n_tok - 1)) * 1000.0 if n_tok > 1 else 0.0
    return {
        "text": "".join(chunks), "n_tok": n_tok, "prompt_tokens": u_prompt,
        "t0": t0, "t_first": t_first or t1, "t1": t1,
        "ttft_s": ttft, "e2e_s": t1 - t0, "tpot_ms": tpot_ms,
        "dec_tps": (max(1, n_tok - 1) / dec_wall) if n_tok > 1 else 0.0,
    }


def make_prompt(approx_tokens, variant=0):
    unit = "Analyze memory bandwidth, quantization accuracy, and MoE routing sparsity in hybrid CPU-NPU LLM serving. "
    reps = max(1, approx_tokens // 18)
    return f"[Req #{variant}] " + (unit * reps) + "\nSummarize in numbered paragraphs."


def run_wave(url, tag, in_len, bs, out_len):
    prompts = [make_prompt(in_len, i) for i in range(bs)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        results = [f.result() for f in [ex.submit(post_chat, url, p, out_len, True) for p in prompts]]
    wall = time.perf_counter() - t0
    tot_tok = sum(r["n_tok"] for r in results)
    rec = {
        "tag": tag, "in_len": in_len, "bs": bs, "out_len": out_len,
        "prompt_tokens_med": int(statistics.median([r["prompt_tokens"] or 0 for r in results])),
        "wave_wall_s": round(wall, 3),
        "ttft_med_s": round(statistics.median(r["ttft_s"] for r in results), 3),
        "tpot_med_ms": round(statistics.median(r["tpot_ms"] for r in results), 2),
        "per_req_dec_med_tps": round(statistics.median(r["dec_tps"] for r in results), 2),
        "agg_dec_tps": round(sum(r["dec_tps"] for r in results), 2),
        "e2e_tps": round(tot_tok / max(1e-6, wall), 2),
    }
    print(f"  [{tag:20s}] ptok={rec['prompt_tokens_med']:5d} ttft={rec['ttft_med_s']:5.2f}s tpot={rec['tpot_med_ms']:6.2f}ms agg={rec['agg_dec_tps']:6.2f} e2e={rec['e2e_tps']:6.2f}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18087")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    mon = ThermalMonitor(3.0)
    mon.start()
    try:
        _ = post_chat(args.url, "Hello", 16)
        sanity = []
        for sid, pr, exp in SANITY_PROMPTS:
            r = post_chat(args.url, pr, 128)
            ok = exp.lower() in r["text"].lower()
            sanity.append({"id": sid, "ok": ok, "n_tok": r["n_tok"], "text": r["text"][:160]})
            print(f"  [SANITY {sid}] ok={ok} n_tok={r['n_tok']}", flush=True)

        waves = []
        for in_len in (384, 1024):
            for bs in (1, 2, 4, 8):
                _ = run_wave(args.url, f"r0_in{in_len}_b{bs}", in_len, bs, 64)
                waves.append(run_wave(args.url, f"in{in_len}_b{bs}_out128", in_len, bs, 128))
        waves.append(run_wave(args.url, "in1024_b1_out512", 1024, 1, 512))
        waves.append(run_wave(args.url, "in4096_b1_out256", 4096, 1, 256))
        # 32K long-context capacity & headroom proof (~25000 * 1.22 = ~30,500 prompt tokens + 256 out < 32768)
        try:
            waves.append(run_wave(args.url, "in30k_b1_out256", 25000, 1, 256))
        except Exception as exc:
            print(f"  [in30k_b1_out256 FAILED] {exc}", flush=True)
            waves.append({"tag": "in30k_b1_out256", "error": str(exc)})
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
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[TP1-W4A8 BENCH DONE] {args.out_json} thermal={out['thermal']}", flush=True)


if __name__ == "__main__":
    main()

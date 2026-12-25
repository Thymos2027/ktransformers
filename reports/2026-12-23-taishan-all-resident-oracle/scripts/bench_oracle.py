#!/usr/bin/env python3
"""Controlled All-Resident NPU Oracle Decode Ceiling Benchmark.

Measures (zero profiler interference during formal waves):
1. End-to-end client TTFT, TPOT, Decode tok/s at:
   - in1024_b1_out128 (r0 warmup + r1, r2 formal)
   - in4096_b1_out128 (r0 warmup + r1, r2 formal)
   - in1024_b1_out256 (r1 formal steady-state)
   - optional in1024_b4_out128 (reference multi-batch; caveat: slot reuse when K < 256)
2. Zero-instrumentation in-graph NPUGraph.replay() device time (`clean_dev_ms`, 15 steps via npu.Event)
   and optional short-window CANN Level1 profiler capture (`kernel_details.csv`) on a dedicated
   separate probe request AFTER all formal timing waves finish!
3. Continuous 3s npu-smi thermal & HBM telemetry with 88C hard safety abort.
"""
import argparse
import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path


class ThermalMonitor:
    def __init__(self, interval_s: float = 3.0, abort_temp_c: int = 88):
        self.interval_s = interval_s
        self.abort_temp_c = abort_temp_c
        self.stop_ev = threading.Event()
        self.samples = []
        self.aborted = False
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
                    for nid, d in rec["npus"].items():
                        if d["temp_c"] >= self.abort_temp_c:
                            self.aborted = True
            except Exception:
                pass
            self.stop_ev.wait(self.interval_s)

    def summary(self) -> dict:
        out = {"n_samples": len(self.samples), "aborted": self.aborted}
        for nid in ("2", "5"):
            temps = [s["npus"][nid]["temp_c"] for s in self.samples if nid in s["npus"]]
            hbms = [s["npus"][nid]["hbm_mib"] for s in self.samples if nid in s["npus"] and "hbm_mib" in s["npus"][nid]]
            pwrs = [s["npus"][nid]["power_w"] for s in self.samples if nid in s["npus"]]
            if temps:
                out[f"npu{nid}_max_temp_c"] = max(temps)
                out[f"npu{nid}_max_hbm_mib"] = max(hbms) if hbms else None
                out[f"npu{nid}_max_power_w"] = max(pwrs) if pwrs else None
        return out


def make_prompt(approx_tokens: int, seed_tag: int = 0) -> str:
    # Deterministic synthetic English prose (~1.3 tokens/word)
    unit = (
        f"Section {seed_tag}: In modern heterogeneous inference systems, memory bandwidth, "
        "cache hierarchy, operator launch latency, and tensor parallelism jointly determine "
        "the achievable token generation speed on NPU accelerators. "
    )
    # ~32 tokens per unit
    reps = max(1, approx_tokens // 34)
    return (unit * reps) + "Summarize the architectural trade-offs in detail:"


def send_req(url: str, prompt: str, max_tokens: int, timeout: int = 300) -> dict:
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    ev_times = []
    usage_comp = None
    usage_prompt = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data: "):
                continue
            s = ln[6:]
            if s == "[DONE]":
                break
            obj = json.loads(s)
            if obj.get("usage"):
                usage_comp = obj["usage"].get("completion_tokens")
                usage_prompt = obj["usage"].get("prompt_tokens")
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    ev_times.append(now)
    t_end = time.perf_counter()
    n_tok = int(usage_comp or len(ev_times))
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    dec_s = (t_end - t_first) if (t_first is not None and n_tok > 1) else 0.0
    tpot_ms = (dec_s * 1000.0 / (n_tok - 1)) if n_tok > 1 else 0.0
    dec_tps = ((n_tok - 1) / dec_s) if dec_s > 0 else 0.0
    # Steady-state TPOT over second half of tokens
    ss_tpot_ms = None
    if len(ev_times) >= 40:
        half = len(ev_times) // 2
        dt = ev_times[-1] - ev_times[half]
        ss_tpot_ms = round(dt * 1000.0 / (len(ev_times) - 1 - half), 3)
    return {
        "prompt_tokens": usage_prompt,
        "completion_tokens": n_tok,
        "ttft_s": round(ttft, 4),
        "tpot_ms": round(tpot_ms, 3),
        "ss_tpot_ms": ss_tpot_ms,
        "decode_tps": round(dec_tps, 2),
        "wall_s": round(t_end - t0, 4),
    }


def run_wave(url: str, approx_in: int, bs: int, max_tokens: int, seed_base: int = 0) -> dict:
    t0 = time.perf_counter()
    if bs == 1:
        r = send_req(url, make_prompt(approx_in, seed_base), max_tokens)
        return r
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        futs = [ex.submit(send_req, url, make_prompt(approx_in, seed_base + i), max_tokens) for i in range(bs)]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tpots = [r["tpot_ms"] for r in res]
    ttfts = [r["ttft_s"] for r in res]
    tot_tok = sum(r["completion_tokens"] for r in res)
    agg_dec = round(sum(r["decode_tps"] for r in res), 2)
    return {
        "bs": bs,
        "prompt_tokens_med": int(statistics.median([r["prompt_tokens"] or 0 for r in res])),
        "completion_tokens_sum": tot_tok,
        "ttft_med_s": round(statistics.median(ttfts), 4),
        "tpot_med_ms": round(statistics.median(tpots), 3),
        "agg_decode_tps": agg_dec,
        "e2e_tps": round(tot_tok / wall, 2),
        "wall_s": round(wall, 4),
    }


def trigger_graph_profile(url: str, exp_dir: Path, tag: str, approx_in: int, bs: int, skip: int = 28, capture: int = 4):
    arm_file = exp_dir / "prof_arm.json"
    ev_file = exp_dir / "prof_events_rank0.jsonl"
    prev_lines = len(ev_file.read_text().splitlines()) if ev_file.exists() else 0
    arm_file.write_text(json.dumps({
        "tag": tag,
        "target_bs": bs,
        "skip": skip,
        "capture": capture,
        "eager": False,
    }))
    try:
        res = run_wave(url, approx_in, bs, max_tokens=skip + capture + 12, seed_base=999)
    finally:
        if arm_file.exists():
            arm_file.unlink()
    time.sleep(2.0)
    prof_rec = None
    if ev_file.exists():
        lines = ev_file.read_text().splitlines()
        for ln in lines[prev_lines:]:
            obj = json.loads(ln)
            if obj.get("tag") == tag:
                prof_rec = obj
    return {"req": res, "prof_event": prof_rec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--capture-prof", action="store_true")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir)
    # Clean any stale prof_arm.json before formal waves
    stale = exp_dir / "prof_arm.json"
    if stale.exists():
        stale.unlink()

    tm = ThermalMonitor(interval_s=3.0, abort_temp_c=88)
    tm.start()
    out = {"arm": args.arm, "waves": {}, "clean_events": {}, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}

    try:
        # 1. Warmup B=1 1K
        print(f"[{args.arm}] Warmup in1024_b1_out32...", flush=True)
        out["waves"]["warmup_1k_b1"] = run_wave(args.url, 1024, 1, 32, seed_base=1)
        assert not tm.aborted, "Thermal abort!"

        # 2. Formal B=1 1K x 2 rounds (out=128) + 1 long round (out=256)
        for r_idx in (1, 2):
            k = f"in1024_b1_out128_r{r_idx}"
            out["waves"][k] = run_wave(args.url, 1024, 1, 128, seed_base=10 + r_idx)
            print(f"[{args.arm}] {k}: {out['waves'][k]}", flush=True)
            assert not tm.aborted, "Thermal abort!"

        out["waves"]["in1024_b1_out256"] = run_wave(args.url, 1024, 1, 256, seed_base=20)
        print(f"[{args.arm}] in1024_b1_out256: {out['waves']['in1024_b1_out256']}", flush=True)

        # 3. Warmup + Formal B=1 4K x 2 rounds (out=128)
        out["waves"]["warmup_4k_b1"] = run_wave(args.url, 4096, 1, 32, seed_base=30)
        for r_idx in (1, 2):
            k = f"in4096_b1_out128_r{r_idx}"
            out["waves"][k] = run_wave(args.url, 4096, 1, 128, seed_base=40 + r_idx)
            print(f"[{args.arm}] {k}: {out['waves'][k]}", flush=True)
            assert not tm.aborted, "Thermal abort!"

        # 4. Reference multi-batch B=4 1K (warmup + formal; note K < 256 intra-batch reuse caveat)
        out["waves"]["warmup_1k_b4"] = run_wave(args.url, 1024, 4, 24, seed_base=60)
        out["waves"]["in1024_b4_out128"] = run_wave(args.url, 1024, 4, 128, seed_base=70)
        print(f"[{args.arm}] in1024_b4_out128: {out['waves']['in1024_b4_out128']}", flush=True)

        # 5. Dedicated clean_dev_ms + optional CANN Level1 profiler probe (AFTER all formal waves!)
        # Even if --capture-prof is not passed, we trigger 15 clean npu.Event steps + 2 prof steps
        # on b1_1k and b1_4k so every arm has exact in-graph clean_dev_ms!
        cap_n = 4 if args.capture_prof else 2
        print(f"[{args.arm}] Capturing clean_dev_ms + profiler (cap={cap_n}) on b1_1k and b1_4k...", flush=True)
        out["clean_events"]["b1_1k"] = trigger_graph_profile(
            args.url, exp_dir, f"{args.arm}_b1_1k", approx_in=1024, bs=1, skip=28, capture=cap_n
        )
        out["clean_events"]["b1_4k"] = trigger_graph_profile(
            args.url, exp_dir, f"{args.arm}_b1_4k", approx_in=4096, bs=1, skip=28, capture=2
        )
        for ck, cv in out["clean_events"].items():
            pe = cv.get("prof_event") or {}
            cd = pe.get("clean_dev_ms") or []
            med_cd = round(statistics.median(cd), 3) if cd else None
            print(f"[{args.arm}] clean_dev_ms[{ck}] med={med_cd} ms (n={len(cd)}) stop_err={pe.get('stop_err')}", flush=True)
    finally:
        tm.stop()
        out["thermal"] = tm.summary()

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[{args.arm}] DONE. Thermal={out['thermal']}", flush=True)


if __name__ == "__main__":
    main()

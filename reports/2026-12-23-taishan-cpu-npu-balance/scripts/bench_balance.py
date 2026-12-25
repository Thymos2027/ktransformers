#!/usr/bin/env python3
"""Controlled 8-Point CPU/NPU Load-Balance Curve Benchmark (TP1 W8A8 K=32, B=1, 1K prompt).

For each split point (m_cpu, 6 - m_cpu):
1. Writes /experiment/split_cfg.json (applied in-place at Prefill entry; zero restart!).
2. Runs r0 warmup (out=24) -> triggers strict 43-layer (m_cpu, m_npu) routing audit.
3. Runs r1 formal zero-touch client decode (in~1093, out=128) -> pure E2E TPOT / tok/s.
4. Runs r2 SAME-REQUEST clean_dev_ms (capture=0, 15 npu.Event steps inside r2 out=128)
   -> gives exact SAME-REQUEST (TPOT_r2, clean_dev_ms_r2, delta = TPOT_r2 - clean_dev_ms_r2)
   and verifies event recording overhead vs r1 is negligible!
5. Optionally runs r3 short CANN Level1 profiler capture (cap=3) for operator breakdown.
"""
import argparse
import json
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
                rec = {"ts": round(time.time(), 1), "npus": {}}
                cur_id = None
                for ln in out.splitlines():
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
                    for d in rec["npus"].values():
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


def make_prompt(approx_tokens: int = 1024, seed_tag: int = 0) -> str:
    unit = (
        f"Section {seed_tag}: In modern heterogeneous inference systems, memory bandwidth, "
        "cache hierarchy, operator launch latency, and tensor parallelism jointly determine "
        "the achievable token generation speed on NPU accelerators. "
    )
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


def run_with_events(url: str, exp_dir: Path, tag: str, prompt: str, max_tokens: int, skip: int, capture: int):
    arm_file = exp_dir / "prof_arm.json"
    ev_file = exp_dir / "prof_events_rank0.jsonl"
    prev_lines = len(ev_file.read_text().splitlines()) if ev_file.exists() else 0
    arm_file.write_text(json.dumps({
        "tag": tag,
        "target_bs": 1,
        "skip": skip,
        "capture": capture,
        "eager": False,
    }))
    try:
        res = send_req(url, prompt, max_tokens=max_tokens)
    finally:
        if arm_file.exists():
            arm_file.unlink()
    time.sleep(1.0 if capture == 0 else 2.5)
    ev_rec = None
    if ev_file.exists():
        for ln in ev_file.read_text().splitlines()[prev_lines:]:
            obj = json.loads(ln)
            if obj.get("tag") == tag:
                ev_rec = obj
    return res, ev_rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--splits", default="6,5,4,3,2,1,0")
    ap.add_argument("--prof-splits", default="6,3,2,1,0")
    ap.add_argument("--oracle-only", action="store_true")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir)
    for fn in ("prof_arm.json", "split_cfg.json"):
        p = exp_dir / fn
        if p.exists():
            p.unlink()

    splits = [0] if args.oracle_only else [int(x) for x in args.splits.split(",") if x.strip()]
    prof_set = set(int(x) for x in args.prof_splits.split(",") if x.strip())

    tm = ThermalMonitor(interval_s=3.0, abort_temp_c=88)
    tm.start()
    out = {"arm": args.arm, "points": {}, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}

    try:
        # Global warmup request to clear any one-time CANN first-shape compilation
        if not args.oracle_only:
            (exp_dir / "split_cfg.json").write_text(json.dumps({"tag": f"{args.arm}_warmup_c3", "m_cpu": 3}))
        print(f"[{args.arm}] Global warmup...", flush=True)
        _ = send_req(args.url, make_prompt(1024, 0), max_tokens=32)

        for m_cpu in splits:
            m_npu = 6 - m_cpu
            pt_key = "oracle_0_6" if args.oracle_only else f"c{m_cpu}_n{m_npu}"
            pt_tag = f"{args.arm}_{pt_key}"
            if not args.oracle_only:
                (exp_dir / "split_cfg.json").write_text(json.dumps({"tag": pt_tag, "m_cpu": m_cpu}))

            # r0 warmup (triggers in-place routing update & 43-layer audit)
            r0 = send_req(args.url, make_prompt(1024, 100 + m_cpu), max_tokens=24)
            # r1 pure zero-touch E2E formal (128 out)
            r1 = send_req(args.url, make_prompt(1024, 200 + m_cpu), max_tokens=128)
            # r2 SAME-REQUEST clean_dev_ms (capture=0, 15 npu.Event steps recorded in steps 56..70, synced once at 71)
            r2, ev2 = run_with_events(
                args.url, exp_dir, f"{pt_tag}_ev", make_prompt(1024, 300 + m_cpu),
                max_tokens=128, skip=70, capture=0,
            )
            cd_list = (ev2 or {}).get("clean_dev_ms") or []
            cd_med = round(statistics.median(cd_list), 3) if cd_list else None
            same_req_gap = round(r2["tpot_ms"] - cd_med, 3) if cd_med is not None else None

            prof_ev = None
            if m_cpu in prof_set:
                _, prof_ev = run_with_events(
                    args.url, exp_dir, f"{pt_tag}_prof", make_prompt(1024, 400 + m_cpu),
                    max_tokens=44, skip=28, capture=3,
                )

            pt_rec = {
                "m_cpu": m_cpu,
                "m_npu": m_npu,
                "r0_warmup": r0,
                "r1_zero_touch": r1,
                "r2_same_req": r2,
                "r2_clean_dev_ms_list": cd_list,
                "r2_clean_dev_ms_med": cd_med,
                "same_req_tpot_minus_dev_ms": same_req_gap,
                "prof_event": prof_ev,
            }
            out["points"][pt_key] = pt_rec
            print(
                f"[{args.arm}] {pt_key:10s} | dev={cd_med:6.3f}ms ({1000/cd_med:5.2f} st/s) | "
                f"r1_tpot={r1['tpot_ms']:6.3f}ms ({r1['decode_tps']:5.2f} t/s) | "
                f"r2_tpot={r2['tpot_ms']:6.3f}ms | same_req_gap={same_req_gap:5.3f}ms | ttft_r1={r1['ttft_s']:.3f}s",
                flush=True,
            )
            assert not tm.aborted, "Thermal abort!"
    finally:
        tm.stop()
        out["thermal"] = tm.summary()

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[{args.arm}] COMPLETE. Thermal={out['thermal']}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""TP2 W4A8 K=160 Decode NPUGraph Operator Pie Chart & Exact Shape Capture.

Captures in ONE warm cached TP2 container (W4A8 pc_ssz K=160, no MTP, no Cut #1/#2/#3):
  1. w4a8_b1_1k: B=1, frozen 1024 -> 64, NPUGraph (skip=24, capture=4, clean_ev=15)
  2. w4a8_b8_1k: B=8, frozen 8x1024 -> 64, NPUGraph (skip=20, capture=3, clean_ev=15)
"""
import concurrent.futures
import json
from pathlib import Path
import statistics
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:18086"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FROZEN_4K_PATH = Path("/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json")
FROZEN_CONC_PATH = Path("/data/deploy/dual-dp2-20261130-v2/frozen-conc-8x1024.json")


def write_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def wait_health(timeout_s=900):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with HTTP.open(urllib.request.Request(BASE + "/health"), timeout=5) as r:
                if r.status == 200:
                    return round(time.monotonic() - t0, 2)
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"/health not ready within {timeout_s}s")


def run_one(input_ids: list[int], max_new_tokens: int) -> dict:
    payload = dict(
        input_ids=input_ids,
        sampling_params=dict(temperature=0.0, max_new_tokens=max_new_tokens, ignore_eos=True),
        stream=True,
    )
    req = urllib.request.Request(
        BASE + "/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_t = None
    last_t = None
    comp = max_new_tokens
    with HTTP.open(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            now = time.perf_counter()
            obj = json.loads(ds)
            if obj.get("text") or obj.get("output_ids"):
                if first_t is None:
                    first_t = now
                last_t = now
            if "meta_info" in obj and "completion_tokens" in obj["meta_info"]:
                comp = obj["meta_info"]["completion_tokens"]
    t_end = time.perf_counter()
    wall_s = t_end - t0
    ttft_s = (first_t - t0) if first_t else wall_s
    dec_s = max((last_t - first_t) if (first_t and last_t and last_t > first_t) else (wall_s - ttft_s), 1e-6)
    return dict(
        ttft_s=round(ttft_s, 4),
        wall_s=round(wall_s, 4),
        tpot_ms=round((dec_s * 1000.0) / max(comp - 1, 1), 3),
        completion_tokens=comp,
    )


def run_wave(prompts: list[list[int]], bs: int, max_new_tokens: int) -> dict:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        futs = [ex.submit(run_one, prompts[i % len(prompts)], max_new_tokens) for i in range(bs)]
        res = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    return dict(
        bs=bs,
        max_new_tokens=max_new_tokens,
        wall_s=round(wall_s, 3),
        med_ttft_s=round(statistics.median(r["ttft_s"] for r in res), 4),
        med_tpot_ms=round(statistics.median(r["tpot_ms"] for r in res), 3),
    )


def find_prof_files(prof_root: Path, tag: str) -> dict:
    out = {}
    for rk in ("rank0", "rank1"):
        rdir = prof_root / tag / rk
        kcsv = sorted(rdir.rglob("kernel_details.csv")) if rdir.exists() else []
        out[rk] = [str(p) for p in kcsv]
    return out


def main():
    remote = Path(sys.argv[1])
    arm_path = remote / "prof_arm.json"
    if arm_path.exists():
        arm_path.unlink()
    for rk in (0, 1):
        ep = remote / f"prof_events_rank{rk}.jsonl"
        if ep.exists():
            ep.unlink()

    startup_s = wait_health(900)
    print(f"[W4A8-PIE] ready in {startup_s}s", flush=True)

    frozen = json.loads(FROZEN_4K_PATH.read_text(encoding="utf-8"))
    p1k = next(x for x in frozen["prefill"] if x["name"] == "prefill_1024")["token_ids"]
    raw_conc = json.loads(FROZEN_CONC_PATH.read_text(encoding="utf-8"))
    items = raw_conc if isinstance(raw_conc, list) else raw_conc.get("prompts", raw_conc.get("cases", []))
    conc_prompts = [c["input_ids"] if "input_ids" in c else c["token_ids"] for c in items]

    # Warmup B=1
    w1 = run_one(p1k, 20)
    print(f"[W4A8-PIE WARM B1] {w1}", flush=True)

    captures = {}
    write_json(arm_path, dict(tag="w4a8_b1_1k", target_bs=1, skip=24, capture=4, eager=False))
    r1 = run_one(p1k, 64)
    if arm_path.exists():
        arm_path.unlink()
    time.sleep(2)
    captures["w4a8_b1_1k"] = dict(req=r1, files=find_prof_files(remote / "prof_out", "w4a8_b1_1k"))
    print(f"[W4A8-PIE b1_1k] {captures['w4a8_b1_1k']}", flush=True)

    # Warmup B=8
    w8 = run_wave(conc_prompts, 8, 20)
    print(f"[W4A8-PIE WARM B8] {w8}", flush=True)

    write_json(arm_path, dict(tag="w4a8_b8_1k", target_bs=8, skip=20, capture=3, eager=False))
    r8 = run_wave(conc_prompts, 8, 64)
    if arm_path.exists():
        arm_path.unlink()
    time.sleep(2)
    captures["w4a8_b8_1k"] = dict(req=r8, files=find_prof_files(remote / "prof_out", "w4a8_b8_1k"))
    print(f"[W4A8-PIE b8_1k] {captures['w4a8_b8_1k']}", flush=True)

    events = {}
    for rk in (0, 1):
        ep = remote / f"prof_events_rank{rk}.jsonl"
        events[f"rank{rk}"] = (
            [json.loads(line) for line in ep.read_text(encoding="utf-8").splitlines() if line.strip()]
            if ep.is_file() else []
        )

    summary = dict(
        passed=bool(captures["w4a8_b1_1k"]["files"]["rank0"] and captures["w4a8_b8_1k"]["files"]["rank0"]),
        startup_s=startup_s,
        captures=captures,
        events=events,
    )
    write_json(remote / "logs/w4a8_pie_summary.json", summary)
    print("[W4A8-PIE COMPLETE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

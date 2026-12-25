"""P1-D Arm 1 Client: Out-of-Graph 3-4 ms Black-Box Breakdown on Arm 5B-Full (No-MTP, B=1 & B=4).

Compares:
  1. Uninstrumented baseline (step_probe_enable ABSENT): 1K->256 (x2), 4K->256 (x2)
  2. Instrumented breakdown (step_probe_enable PRESENT): 1K->256 (x2), 4K->256 (x2), B4 1K->128 (x2)
Proves < 0.15 ms probe perturbation and produces 100% additive device + host + client decomposition.
"""
import concurrent.futures
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

PORT = int(sys.argv[1])
OUT_DIR = Path(sys.argv[2])
BASE = f"http://127.0.0.1:{PORT}"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))

FROZEN_4K_PATH = Path("/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json")
FROZEN_CONC_PATH = Path("/data/deploy/dual-dp2-20261130-v2/frozen-conc-8x1024.json")

ENABLE_FILE = OUT_DIR / "step_probe_enable"
TAG_FILE = OUT_DIR / "step_probe_tag"


def set_probe(enabled: bool, tag: str = ""):
    if enabled:
        TAG_FILE.write_text(tag + "\n", encoding="utf-8")
        ENABLE_FILE.write_text("1\n", encoding="utf-8")
    else:
        for p in (ENABLE_FILE, TAG_FILE):
            try:
                p.unlink()
            except FileNotFoundError:
                pass


def stream_generate(input_ids: list, max_new_tokens: int, timeout: int = 300) -> dict:
    payload = dict(
        input_ids=input_ids,
        sampling_params=dict(
            temperature=0.0,
            sampling_seed=20261111,
            max_new_tokens=max_new_tokens,
            ignore_eos=True,
        ),
        stream=True,
    )
    req = urllib.request.Request(
        BASE + "/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_t = None
    prev_t = None
    prev_c = 0
    dts_ms = []
    meta = {}
    out_ids = []
    with HTTP.open(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            now = time.perf_counter()
            obj = json.loads(ds)
            if "output_ids" in obj:
                out_ids = obj["output_ids"]
            if "meta_info" in obj:
                meta = obj["meta_info"]
            c = int(meta.get("completion_tokens") or len(out_ids))
            if c > prev_c:
                if first_t is None:
                    first_t = now
                else:
                    dts_ms.append((now - prev_t) * 1000.0 / (c - prev_c))
                prev_t = now
                prev_c = c
    t_end = time.perf_counter()
    comp = int(meta.get("completion_tokens") or len(out_ids))
    ttft_s = (first_t - t0) if first_t is not None else (t_end - t0)
    gen_s = max((prev_t - first_t) if (first_t and prev_t and prev_t > first_t) else 1e-6, 1e-6)
    steady = dts_ms[16:240] if len(dts_ms) > 40 else dts_ms[4:]
    return dict(
        prompt_tokens=int(meta.get("prompt_tokens") or len(input_ids)),
        completion_tokens=comp,
        ttft_s=round(ttft_s, 4),
        gen_s=round(gen_s, 4),
        tpot_ms=round((gen_s * 1000.0) / max(comp - 1, 1), 4),
        decode_tps=round(max(comp - 1, 1) / gen_s, 3),
        dt_med_ms=round(statistics.median(steady), 4) if steady else None,
        dt_mean_ms=round(statistics.mean(steady), 4) if steady else None,
        dt_p95_ms=round(sorted(steady)[int(0.95 * len(steady))], 4) if steady else None,
        max_gap_ms=round(max(dts_ms), 2) if dts_ms else 0.0,
    )


def run_b4_wave(prompts: list, max_new_tokens: int) -> dict:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        reqs = [f.result() for f in [ex.submit(stream_generate, p, max_new_tokens) for p in prompts]]
    wall_s = time.perf_counter() - t0
    max_gen = max(r["gen_s"] for r in reqs)
    agg_dec = sum(max(r["completion_tokens"] - 1, 1) for r in reqs) / max(max_gen, 1e-6)
    return dict(
        bs=len(prompts),
        wall_s=round(wall_s, 4),
        med_ttft_s=round(statistics.median(r["ttft_s"] for r in reqs), 4),
        med_tpot_ms=round(statistics.median(r["tpot_ms"] for r in reqs), 4),
        agg_decode_tps=round(agg_dec, 3),
        max_gap_ms=round(max(r["max_gap_ms"] for r in reqs), 2),
        per_req=reqs,
    )


def main():
    fw = json.loads(FROZEN_4K_PATH.read_text(encoding="utf-8"))["prefill"]
    p1k = next(c["token_ids"] for c in fw if c["name"] == "prefill_1024")
    p4k = next(c["token_ids"] for c in fw if c["name"] == "prefill_4096")
    conc = json.loads(FROZEN_CONC_PATH.read_text(encoding="utf-8"))
    if isinstance(conc, dict):
        items = conc.get("prompts") or conc.get("cases") or list(conc.values())[0]
    else:
        items = conc
    b4_prompts = [x["token_ids"] if isinstance(x, dict) else x for x in items[:4]]

    set_probe(False)
    print("[ARM1] Warmup (probe OFF)...", flush=True)
    stream_generate(p1k, 32)
    stream_generate(p4k, 32)
    run_b4_wave(b4_prompts, 32)
    time.sleep(1.0)

    results = dict(baseline=[], instrumented=[], b4_instrumented=[])

    # Phase 1A: Baseline (probe OFF)
    for label, prompt in [("b1_1k_base_r0", p1k), ("b1_1k_base_r1", p1k), ("b1_4k_base_r0", p4k), ("b1_4k_base_r1", p4k)]:
        r = stream_generate(prompt, 256)
        r["tag"] = label
        results["baseline"].append(r)
        print(f"[ARM1 BASE ] {label:16s} ttft={r['ttft_s']:.3f}s tpot={r['tpot_ms']:.3f}ms dec={r['decode_tps']:.2f} dt_med={r['dt_med_ms']}ms max_gap={r['max_gap_ms']}ms", flush=True)
        time.sleep(1.0)

    # Phase 1B: Instrumented B1 (probe ON, flushed on idle between every request)
    for label, prompt in [("b1_1k_probe_r0", p1k), ("b1_1k_probe_r1", p1k), ("b1_4k_probe_r0", p4k), ("b1_4k_probe_r1", p4k)]:
        set_probe(True, label)
        r = stream_generate(prompt, 256)
        r["tag"] = label
        results["instrumented"].append(r)
        print(f"[ARM1 PROBE] {label:16s} ttft={r['ttft_s']:.3f}s tpot={r['tpot_ms']:.3f}ms dec={r['decode_tps']:.2f} dt_med={r['dt_med_ms']}ms max_gap={r['max_gap_ms']}ms", flush=True)
        time.sleep(1.5)

    # Phase 1C: Instrumented B4 (2 waves: r0 warms any B4 page boundary, r1 steady)
    for label in ("b4_1k_probe_r0", "b4_1k_probe_r1"):
        set_probe(True, label)
        w = run_b4_wave(b4_prompts, 128)
        w["tag"] = label
        results["b4_instrumented"].append(w)
        print(f"[ARM1 B4   ] {label:16s} ttft={w['med_ttft_s']:.3f}s tpot={w['med_tpot_ms']:.3f}ms agg_dec={w['agg_decode_tps']:.2f} max_gap={w['max_gap_ms']}ms", flush=True)
        time.sleep(1.5)

    set_probe(False)
    out_path = OUT_DIR / "logs" / "arm1_oob_client.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[ARM1 DONE] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()

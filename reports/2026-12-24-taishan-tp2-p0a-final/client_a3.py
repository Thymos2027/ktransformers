"""P0-A3: Strict ABBA performance client for Arm 5B-Full (No-MTP) vs Arm 5-Full (Adaptive MTP2).

Workloads (every shape runs 1 cold/first wave + 3 hot waves, all frozen input IDs):
  - b1_1k_128, b1_1k_512, b1_1k_1000
  - b1_4k_512, b1_4k_1000
  - b4_1k_128, b4_1k_256
  - b8_1k_128, b8_1k_256
Records per-wave TTFT, TPOT, decode_tps, agg_decode_tps, wave e2e_tps, max inter-token gap,
top-3 stalls with UTC timestamps, server-log accept_len/accept_rate/batch-splits/graph audit,
and KV pool / post-load memory stats.
"""
import concurrent.futures
import datetime
import hashlib
import json
import re
import statistics
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:18096"
LOGS = Path("logs")

WAVES = [
    ("b1_1k_128",  1, "1024", 128),
    ("b1_1k_512",  1, "1024", 512),
    ("b1_1k_1000", 1, "1024", 1000),
    ("b1_4k_512",  1, "4096", 512),
    ("b1_4k_1000", 1, "4096", 1000),
    ("b4_1k_128",  4, "b1024", 128),
    ("b4_1k_256",  4, "b1024", 256),
    ("b8_1k_128",  8, "b1024", 128),
    ("b8_1k_256",  8, "b1024", 256),
]


def post(path, data):
    return urlopen(
        Request(BASE + path, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"}),
        timeout=1200,
    )


def generate_stream(ids, length):
    t0_utc = time.time()
    start = time.monotonic()
    events, tokens = [], []
    meta = {}
    with post(
        "/generate",
        dict(input_ids=ids, stream=True, sampling_params=dict(temperature=0.0, max_new_tokens=length, ignore_eos=True)),
    ) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            now = time.monotonic() - start
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError(str(obj)[:500])
            meta = obj["meta_info"]
            part = obj.get("output_ids") or []
            count = int(meta.get("completion_tokens") or len(part))
            if part:
                if len(part) == count:
                    tokens = part
                elif len(tokens) + len(part) == count:
                    tokens.extend(part)
            if count and (not events or count > events[-1][1]):
                events.append((now, count))
    wall = time.monotonic() - start
    t1_utc = time.time()
    assert len(tokens) == length == events[-1][1] and len(events) > 1, (len(tokens), length)
    assert meta["prompt_tokens"] == len(ids)
    ttft, first = events[0]
    dur = events[-1][0] - ttft
    gaps = [
        (round(1000 * (b[0] - a[0]), 2), a[1], b[1], round(t0_utc + a[0], 3), round(t0_utc + b[0], 3))
        for a, b in zip(events, events[1:])
    ]
    top3_gaps = sorted(gaps, key=lambda x: x[0], reverse=True)[:3]
    out_sha = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:16]
    return dict(
        utc_start=round(t0_utc, 3),
        utc_end=round(t1_utc, 3),
        prompt_tokens=len(ids),
        completion_tokens=length,
        out_sha=out_sha,
        ttft_s=round(ttft, 4),
        wall_s=round(wall, 4),
        tpot_ms=round(1000 * dur / (length - first), 3),
        decode_tps=round((length - first) / dur, 3),
        e2e_tps=round(length / wall, 3),
        max_gap_ms=top3_gaps[0][0] if top3_gaps else 0.0,
        top3_gaps=top3_gaps,
        spec_verify_ct=meta.get("spec_verify_ct"),
    )


def parse_server_log(log_text, wave_windows):
    """Extract pool sizes, memory, audit flags, and per-wave UTC-aligned prefill/decode telemetry."""
    pools = re.findall(r"DSV4 pool sizes:.*", log_text)
    loads = re.findall(r"Load weight end\..*", log_text)
    captures = re.findall(r"Capture .* NPU graph end\..*", log_text)

    # Parse timestamped Prefill/Decode lines (container logs are UTC: [YYYY-MM-DD HH:MM:SS TP0])
    prefills = []
    decodes = []
    decode_graph_false = 0
    ts_re = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) TP0\]\s+(.*)$")
    for line in log_text.splitlines():
        m = ts_re.match(line)
        if not m:
            continue
        dt = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=datetime.timezone.utc)
        ts = dt.timestamp()
        body = m.group(2)
        if body.startswith("Prefill batch,"):
            nr = re.search(r"#new-seq:\s*(\d+)", body)
            nt = re.search(r"#new-token:\s*(\d+)", body)
            prefills.append(dict(ts=ts, new_seq=int(nr.group(1)) if nr else None, new_tok=int(nt.group(1)) if nt else None))
        elif body.startswith("Decode batch,"):
            if "npu graph: False" in body:
                decode_graph_false += 1
            rr = re.search(r"#running-req:\s*(\d+)", body)
            al = re.search(r"accept len:\s*([\d.]+)", body)
            ar = re.search(r"accept rate:\s*([\d.]+)", body)
            gt = re.search(r"gen throughput \(token/s\):\s*([\d.]+)", body)
            decodes.append(
                dict(
                    ts=ts,
                    running_req=int(rr.group(1)) if rr else None,
                    accept_len=float(al.group(1)) if al else None,
                    accept_rate=float(ar.group(1)) if ar else None,
                    gen_tps=float(gt.group(1)) if gt else None,
                )
            )

    per_wave = {}
    for wtag, t0, t1 in wave_windows:
        pf = [x for x in prefills if (t0 - 1.5) <= x["ts"] <= (t1 + 1.5)]
        dc = [x for x in decodes if (t0 - 1.0) <= x["ts"] <= (t1 + 1.5)]
        als = [x["accept_len"] for x in dc if x["accept_len"] is not None]
        gts = [x["gen_tps"] for x in dc if x["gen_tps"] is not None]
        per_wave[wtag] = dict(
            prefill_splits=[x["new_seq"] for x in pf],
            prefill_tokens=[x["new_tok"] for x in pf],
            n_decode_logs=len(dc),
            accept_len_med=round(statistics.median(als), 3) if als else None,
            accept_len_min=round(min(als), 3) if als else None,
            accept_len_max=round(max(als), 3) if als else None,
            srv_gen_tps_min=round(min(gts), 2) if gts else None,
            srv_gen_tps_med=round(statistics.median(gts), 2) if gts else None,
            srv_gen_tps_max=round(max(gts), 2) if gts else None,
        )

    return dict(
        pools=pools[:2],
        loads=loads[:4],
        captures=captures[:4],
        total_decode_logs=len(decodes),
        decode_graph_false=decode_graph_false,
        per_wave=per_wave,
    )


def audit(arm, log, srv_info):
    is_mtp = "_mtp_" in arm
    for marker in ("HCPRE_AIV", "FUSED_QNORM_ROPE_AIV", "W8A8_NZ_GEMV", "CUT4A_BF16_CUBE", "CUT4B_MASK_ROUTE"):
        assert f"[KT_{marker} AUDIT] active=True" in log, marker
    assert "[KT_PREFILL_V6_W4A8_SPLIT]" in log and "K_res=160 E_cold=96" in log
    assert "direct_cpp=True" in log and "[KT_SHARED_OVERLAP AUDIT]" in log
    assert srv_info["total_decode_logs"] > 0 and srv_info["decode_graph_false"] == 0, srv_info["decode_graph_false"]
    if is_mtp:
        assert "Capture target verify NPU graph end" in log
    else:
        assert "Capture target verify NPU graph end" not in log


def main(arm):
    inp = json.loads(Path("p0a_inputs.json").read_text())
    dest = LOGS / f"{arm}.jsonl"
    wave_windows = []
    all_waves = {}

    for name, bs, src_key, n_out in WAVES:
        if bs == 1:
            batch_inputs = [inp["b1"][src_key]]
        else:
            batch_inputs = [inp["b1024"][i] for i in range(bs)]

        # 1 cold wave + 3 hot waves (4 total per shape)
        reps = []
        for rep in range(4):
            wtag = f"{name}_{'cold' if rep == 0 else f'hot{rep}'}"
            Path("point.json").write_text(json.dumps(dict(arm=arm, wave=wtag, time=time.time())))
            t0_utc = time.time()
            t0_mono = time.monotonic()
            if bs == 1:
                items = [generate_stream(batch_inputs[0], n_out)]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
                    futs = [ex.submit(generate_stream, batch_inputs[i], n_out) for i in range(bs)]
                    items = [f.result() for f in futs]
            wall_s = round(time.monotonic() - t0_mono, 4)
            t1_utc = time.time()
            wave_windows.append((wtag, t0_utc, t1_utc))

            rec = dict(
                tag=wtag,
                shape=name,
                bs=bs,
                n_out=n_out,
                is_cold=(rep == 0),
                utc_start=round(t0_utc, 3),
                utc_end=round(t1_utc, 3),
                wall_s=wall_s,
                med_ttft_s=round(statistics.median(x["ttft_s"] for x in items), 4),
                max_ttft_s=round(max(x["ttft_s"] for x in items), 4),
                med_tpot_ms=round(statistics.median(x["tpot_ms"] for x in items), 3),
                agg_decode_tps=round(sum(x["decode_tps"] for x in items), 3),
                wave_e2e_tps=round((bs * n_out) / max(wall_s, 1e-6), 3),
                max_gap_ms=round(max(x["max_gap_ms"] for x in items), 2),
                items=items,
            )
            with dest.open("a", encoding="utf-8") as f:
                print(json.dumps(rec), file=f)
            reps.append(rec)
            print(
                f"{arm} {wtag:16s} ttft={rec['med_ttft_s']:.3f}s tpot={rec['med_tpot_ms']:.2f}ms "
                f"agg_dec={rec['agg_decode_tps']:.2f} e2e={rec['wave_e2e_tps']:.2f} max_gap={rec['max_gap_ms']:.1f}ms",
                flush=True,
            )

        hot = reps[1:]
        all_waves[name] = dict(
            cold=dict(
                ttft_s=reps[0]["med_ttft_s"],
                tpot_ms=reps[0]["med_tpot_ms"],
                agg_decode_tps=reps[0]["agg_decode_tps"],
                wave_e2e_tps=reps[0]["wave_e2e_tps"],
                wall_s=reps[0]["wall_s"],
                max_gap_ms=reps[0]["max_gap_ms"],
            ),
            hot_median=dict(
                ttft_s=round(statistics.median(x["med_ttft_s"] for x in hot), 4),
                tpot_ms=round(statistics.median(x["med_tpot_ms"] for x in hot), 3),
                agg_decode_tps=round(statistics.median(x["agg_decode_tps"] for x in hot), 3),
                wave_e2e_tps=round(statistics.median(x["wave_e2e_tps"] for x in hot), 3),
                wall_s=round(statistics.median(x["wall_s"] for x in hot), 4),
                max_gap_ms=round(max(x["max_gap_ms"] for x in hot), 2),
                hot_agg_dec_all=[x["agg_decode_tps"] for x in hot],
                hot_e2e_all=[x["wave_e2e_tps"] for x in hot],
                hot_max_gap_all=[x["max_gap_ms"] for x in hot],
            ),
        )

    time.sleep(2)
    log = (LOGS / f"{arm}.log").read_text(errors="replace")
    srv_info = parse_server_log(log, wave_windows)
    audit(arm, log, srv_info)

    summary = dict(arm=arm, shapes=all_waves, server=srv_info)
    (LOGS / f"{arm}.json").write_text(json.dumps(summary, indent=2))
    print(f"VERIFIED {arm} shapes={len(all_waves)} graphF={srv_info['decode_graph_false']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

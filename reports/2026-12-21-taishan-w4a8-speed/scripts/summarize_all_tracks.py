#!/usr/bin/env python3
import json
from pathlib import Path

L = Path(r"E:\Coder\LLM\ktransformers\reports\2026-12-21-taishan-w4a8-speed\logs")
arms = [
    ("Arm1A nomtp_v6", "bench_w4a8_k160_nomtp_v6.json"),
    ("Arm5B ops1234a", "bench_w4a8_k160_nomtp_v6_ops1234a.json"),
    ("Arm5B-Full ops1234ab", "bench_w4a8_k160_nomtp_v6_ops1234ab.json"),
    ("Arm4 mtp_ops123", "bench_w4a8_k160_mtp_b4_v6_ops123.json"),
    ("Arm5A mtp_ops1234a", "bench_w4a8_k160_mtp_b4_v6_ops1234a.json"),
    ("Arm5-Full mtp_ops1234ab", "bench_w4a8_k160_mtp_b4_v6_ops1234ab.json"),
]
keys = [
    "in384_b1_out128",
    "in1024_b1_out128",
    "in1024_b2_out128",
    "in384_b4_out128",
    "in1024_b4_out128",
    "in384_b8_out128",
    "in1024_b8_out128",
    "in1024_b8_out256",
    "in4096_b1_out512",
]
print("=== TP2 SPEED ARMS ===")
for name, fn in arms:
    p = L / fn
    if not p.exists():
        print(f"{name}: MISSING ({fn})")
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    wm = {w["tag"]: w for w in d.get("waves", [])}
    print(f"\n[{name}] startup={d.get('startup_s')}s gf={d.get('graph_false_count')} thermal={d.get('thermal')}")
    for k in keys:
        w = wm.get(k)
        if w:
            print(f"  {k:18s}: ttft={w['ttft_med_s']:5.2f}s tpot={w['tpot_med_ms']:5.2f}ms agg={w['agg_dec_tps']:6.2f} e2e={w['e2e_tps']:6.2f}")

print("\n=== TP1 ARMS ===")
for fn in ("tp1_w4a8_k72_32k.json", "tp1_w4a8_k80_32k.json"):
    d = json.loads((L / fn).read_text(encoding="utf-8"))
    print(f"\n[{d['arm']}] sanity={d['sanity_pass']}/{d['sanity_total']} thermal={d['thermal']}")
    for w in d["waves"]:
        print(f"  {w['tag']:18s}: ptok={w['prompt_tokens_med']:5d} ttft={w['ttft_med_s']:6.2f}s tpot={w['tpot_med_ms']:5.2f}ms agg={w['agg_dec_tps']:6.2f} e2e={w['e2e_tps']:6.2f}")

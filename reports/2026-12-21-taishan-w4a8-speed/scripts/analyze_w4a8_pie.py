#!/usr/bin/env python3
"""Analyze W4A8 K=160 TP2 Decode NPUGraph kernel_details.csv (b1_1k & b8_1k)."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

root = Path("/data/deploy/dsv4-w4a8-speed-20261221")
summary = json.loads((root / "logs/w4a8_pie_summary.json").read_text())
report = {}

for tag in ("w4a8_b1_1k", "w4a8_b8_1k"):
    ev = [e for e in summary["events"]["rank0"] if e["tag"] == tag][0]
    clean_med = statistics.median(ev["clean_dev_ms"])
    prof_med = statistics.median(ev["prof_dev_ms"])
    n_steps = len(ev["prof_dev_ms"])
    csv_path = Path(summary["captures"][tag]["files"]["rank0"][0])
    rows = list(csv.DictReader(csv_path.open()))
    by_op = defaultdict(
        lambda: {
            "dur_us": 0.0, "n": 0, "types": set(), "shapes": set(), "blks": set(),
            "cm2": [], "csc": [], "mac": [], "vm2": [], "vsc": [], "vec": [],
        }
    )
    by_op_shape = defaultdict(lambda: {"dur_us": 0.0, "n": 0, "core": "", "blk": "", "cm2": [], "csc": [], "mac": [], "vm2": [], "vsc": []})
    total_dur_us = 0.0
    starts, ends = [], []
    for r in rows:
        dur = float(r.get("Duration(us)") or 0.0)
        st = float(r.get("Start Time(us)") or 0.0)
        starts.append(st)
        ends.append(st + dur)
        total_dur_us += dur
        op = r.get("Type") or r.get("Name") or "unknown"
        d = by_op[op]
        d["dur_us"] += dur
        d["n"] += 1
        core = r.get("Accelerator Core", "")
        sh = r.get("Input Shapes", "")
        bn = r.get("Block Dim", "")
        d["types"].add(core)
        if sh:
            d["shapes"].add(sh[:80])
        if bn:
            d["blks"].add(bn)
        ds = by_op_shape[(op, sh[:70])]
        ds["dur_us"] += dur
        ds["n"] += 1
        ds["core"] = core
        ds["blk"] = bn
        for k, col in [
            ("cm2", "aic_mte2_ratio"), ("csc", "aic_scalar_ratio"), ("mac", "aic_mac_ratio"),
            ("vm2", "aiv_mte2_ratio"), ("vsc", "aiv_scalar_ratio"), ("vec", "aiv_vec_ratio"),
        ]:
            v = r.get(col, "")
            if v and v != "N/A":
                try:
                    fv = float(v)
                    d[k].append(fv)
                    if k in ds:
                        ds[k].append(fv)
                except ValueError:
                    pass

    order = sorted(zip(starts, ends))
    merged = []
    for s, e in order:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    busy_us = sum(e - s for s, e in merged)
    gaps_gt50 = sum(
        (merged[i + 1][0] - merged[i][1])
        for i in range(len(merged) - 1)
        if 50 < (merged[i + 1][0] - merged[i][1]) < 2000
    )
    gaps_gt50_cnt = sum(
        1 for i in range(len(merged) - 1) if 50 < (merged[i + 1][0] - merged[i][1]) < 2000
    )

    print(f"================ {tag} (steps={n_steps}, clean_dev_ms={clean_med:.2f}ms, prof_dev_ms={prof_med:.2f}ms) ================")
    print(
        f"  kernel_sum/step={total_dur_us/n_steps/1000:.3f}ms  "
        f"busy_union/step={busy_us/n_steps/1000:.3f}ms  "
        f"exposed_wait_gaps(>50us)/step={gaps_gt50/n_steps/1000:.3f}ms ({gaps_gt50_cnt/n_steps:.1f}/step)  "
        f"kernels/step={len(rows)/n_steps:.0f}"
    )
    ranked = sorted(by_op.items(), key=lambda kv: -kv[1]["dur_us"])
    print(f"  {'OpType':32s} {'ms/st':>7s} {'calls':>6s} {'avg_us':>7s} {'Core':10s} {'Blk':8s} {'m2':>6s} {'sc':>6s} {'mv':>6s}  SampleShape")
    top_ops = []
    for op, d in ranked[:25]:
        ms = d["dur_us"] / n_steps / 1000.0
        calls = d["n"] / n_steps
        avg = d["dur_us"] / d["n"]
        core = ",".join(sorted(x for x in d["types"] if x))[:10]
        blk = ",".join(sorted(d["blks"]))[:8]
        m2 = statistics.mean(d["cm2"]) if d["cm2"] else (statistics.mean(d["vm2"]) if d["vm2"] else -1.0)
        sc = statistics.mean(d["csc"]) if d["csc"] else (statistics.mean(d["vsc"]) if d["vsc"] else -1.0)
        mc = statistics.mean(d["mac"]) if d["mac"] else (statistics.mean(d["vec"]) if d["vec"] else -1.0)
        sh = sorted(d["shapes"])[0] if d["shapes"] else ""
        print(f"  {op:32s} {ms:7.3f} {calls:6.1f} {avg:7.1f} {core:10s} {blk:8s} {m2:6.2f} {sc:6.2f} {mc:6.2f}  {sh[:52]}")
        top_ops.append(dict(op=op, ms=round(ms, 3), calls=round(calls, 1), avg_us=round(avg, 1), core=core, blk=blk, m2=round(m2, 2), sc=round(sc, 2), mv=round(mc, 2), shape=sh[:60]))

    print("  --- Top (OpType, Shape) Breakdown ---")
    ranked_sh = sorted(by_op_shape.items(), key=lambda kv: -kv[1]["dur_us"])
    for (op, sh), d in ranked_sh[:22]:
        ms = d["dur_us"] / n_steps / 1000.0
        calls = d["n"] / n_steps
        avg = d["dur_us"] / d["n"]
        m2 = statistics.mean(d["cm2"]) if d["cm2"] else (statistics.mean(d["vm2"]) if d["vm2"] else -1.0)
        sc = statistics.mean(d["csc"]) if d["csc"] else (statistics.mean(d["vsc"]) if d["vsc"] else -1.0)
        print(f"    {op:28s} {ms:6.3f}ms ({calls:5.1f}x {avg:5.1f}us) blk={d['blk']:4s} m2={m2:4.2f} sc={sc:4.2f} | {sh}")

    report[tag] = dict(
        clean_dev_ms=round(clean_med, 3),
        prof_dev_ms=round(prof_med, 3),
        kernel_sum_ms=round(total_dur_us / n_steps / 1000.0, 3),
        busy_union_ms=round(busy_us / n_steps / 1000.0, 3),
        exposed_wait_gt50_ms=round(gaps_gt50 / n_steps / 1000.0, 3),
        exposed_wait_gt50_cnt=round(gaps_gt50_cnt / n_steps, 1),
        kernels_per_step=round(len(rows) / n_steps, 1),
        top_ops=top_ops,
    )

(root / "logs/w4a8_pie_analysis.json").write_text(json.dumps(report, indent=2))
print("[PIE ANALYSIS SAVED]")

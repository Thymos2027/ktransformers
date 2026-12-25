#!/usr/bin/env python3
"""Parse CANN Level1 kernel_details.csv for All-Resident NPU Oracle arms (TP1 & TP2).

Produces 99%+ wall-clock closed main-stream operator breakdowns for each profiled arm.
"""
import collections
import csv
import json
import statistics
import sys
from pathlib import Path


def short_type(tp: str) -> str:
    for k in (
        "QuantBatchMatmulV3",
        "GroupedMatmul",
        "BatchMatMulV2",
        "MatMulV2",
        "SparseAttnSharedkv",
        "QuantLightningIndexer",
        "Compressor",
        "HcPre",
        "HcPost",
        "InplacePartialRotaryMul",
        "RmsNorm",
        "DynamicQuant",
        "MoeInitRoutingV3",
        "MoeInitRouting",
        "MoeFinalizeRoutingV2",
        "MoeFinalizeRouting",
        "MoeGatingTopKHash",
        "MoeGatingTopK",
        "DequantSwigluQuant",
        "SwiGlu",
        "hcom_allReduce_",
    ):
        if k in tp:
            return k
    return tp.split("_")[0] if "_" in tp else tp


def load_tasks(kcsv: Path):
    rows = []
    with kcsv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            st = float(r["Start Time(us)"])
            dur = float(r["Duration(us)"] or 0.0)
            rows.append(
                dict(
                    st=st,
                    en=st + dur,
                    dur=dur,
                    sid=r["Stream ID"],
                    tp=r["Type"],
                    short=short_type(r["Type"]),
                    nm=r["Name"],
                )
            )
    rows.sort(key=lambda x: (x["st"], x["en"]))
    return rows


def split_steps(tasks):
    hc_idxs = [i for i, x in enumerate(tasks) if x["short"] == "HcPre"]
    n_steps = len(hc_idxs) // 86
    steps = []
    for s in range(n_steps):
        first_hc = hc_idxs[s * 86]
        last_hc = hc_idxs[s * 86 + 85]
        lo = first_hc
        while lo > 0 and (tasks[lo]["st"] - tasks[lo - 1]["en"] < 200.0) and (tasks[first_hc]["st"] - tasks[lo - 1]["st"] < 800.0):
            lo -= 1
        hi = last_hc
        seen_lm = False
        while hi + 1 < len(tasks) and (tasks[hi + 1]["st"] - tasks[last_hc]["en"] < 4000.0):
            if seen_lm and (tasks[hi + 1]["st"] - tasks[hi]["en"] > 80.0):
                break
            hi += 1
            if tasks[hi]["short"] == "MatMulV2" and tasks[hi]["dur"] > 100.0:
                seen_lm = True
            elif seen_lm and tasks[hi]["short"] == "Cast":
                break
        steps.append(tasks[lo : hi + 1])
    return steps


def analyze_step(step_tasks):
    sid_counts = collections.Counter(x["sid"] for x in step_tasks if x["sid"] != "N/A")
    main_sid = sid_counts.most_common(1)[0][0]
    main = [x for x in step_tasks if x["sid"] == main_sid]
    hccl = [x for x in step_tasks if "hcom_" in x["tp"] or "AllReduce" in x["tp"]]

    # Compute merged timeline wall of main + hccl (since AllReduce runs on comm stream while main waits!)
    wall_us = main[-1]["en"] - main[0]["st"]
    hc_idxs = [i for i, x in enumerate(main) if x["short"] == "HcPre"]

    b = collections.OrderedDict([
        ("attn_all", 0.0),
        ("mhc_pre_post", 0.0),
        ("shared_experts", 0.0),
        ("router_gating", 0.0),
        ("npu_moe_gmm", 0.0),
        ("npu_moe_other", 0.0),
        ("hccl_allreduce_wait", 0.0),
        ("lm_head_and_embed", 0.0),
        ("inter_kernel_gap", 0.0),
    ])
    hccl_exec_us = sum(x["dur"] for x in hccl)
    hccl_count = len(hccl)

    def add(idx, cat):
        t = main[idx]
        b[cat] += t["dur"]
        if idx > 0:
            gap = max(0.0, t["st"] - main[idx - 1]["en"])
            # Check if an HCCL op overlapped this main-stream gap
            g0, g1 = main[idx - 1]["en"], t["st"]
            ov = False
            if gap > 10.0 and hccl:
                for h in hccl:
                    if h["en"] > g0 and h["st"] < g1:
                        ov = True
                        break
            if ov:
                b["hccl_allreduce_wait"] += gap
            else:
                b["inter_kernel_gap"] += gap

    for i in range(0, hc_idxs[0] if hc_idxs else len(main)):
        add(i, "lm_head_and_embed")

    for seg_i, lo in enumerate(hc_idxs):
        hi = hc_idxs[seg_i + 1] if seg_i + 1 < len(hc_idxs) else len(main)
        seg = main[lo:hi]
        is_moe = any(x["short"] == "GroupedMatmul" for x in seg)
        tail_split = len(seg)
        if seg_i == len(hc_idxs) - 1:
            for k in range(len(seg) - 1, -1, -1):
                if seg[k]["short"] == "HcPost":
                    tail_split = k + 1
                    break

        if is_moe:
            router_pos = next((k for k, x in enumerate(seg[:tail_split]) if x["short"] == "MatMulV2"), None)
            gating_pos = next((k for k, x in enumerate(seg[:tail_split]) if x["short"] in ("MoeGatingTopKHash", "MoeGatingTopK")), None)
            # In HashTopK layers (L0..L2), there is no MoeGatingTopKHash; router ends at MoeInitRouting
            init_pos = next((k for k, x in enumerate(seg[:tail_split]) if "MoeInitRouting" in x["short"]), None)
            moe_start = init_pos if init_pos is not None else ((gating_pos + 1) if gating_pos is not None else (router_pos + 1 if router_pos is not None else 1))
            for k in range(tail_split):
                gidx = lo + k
                sh = seg[k]["short"]
                if sh in ("HcPre", "HcPost"):
                    add(gidx, "mhc_pre_post")
                elif router_pos is not None and k < router_pos:
                    add(gidx, "shared_experts")
                elif router_pos is not None and k < moe_start:
                    add(gidx, "router_gating")
                elif sh == "GroupedMatmul":
                    add(gidx, "npu_moe_gmm")
                else:
                    add(gidx, "npu_moe_other")
        else:
            for k in range(tail_split):
                gidx = lo + k
                sh = seg[k]["short"]
                if sh in ("HcPre", "HcPost"):
                    add(gidx, "mhc_pre_post")
                else:
                    add(gidx, "attn_all")

        if tail_split < len(seg):
            for k in range(tail_split, len(seg)):
                add(lo + k, "lm_head_and_embed")

    summed_us = sum(b.values())
    return {
        "wall_ms": round(wall_us / 1000.0, 3),
        "summed_ms": round(summed_us / 1000.0, 3),
        "closure_pct": round(summed_us / wall_us * 100.0, 2) if wall_us > 0 else 0.0,
        "main_kernels": len(main),
        "hccl_count": hccl_count,
        "hccl_pure_exec_ms": round(hccl_exec_us / 1000.0, 3),
        "buckets_ms": {k: round(v / 1000.0, 3) for k, v in b.items()},
    }


def main():
    prof_root = Path(sys.argv[1])
    out_json = Path(sys.argv[2])
    summary = {}
    for arm_dir in sorted(prof_root.iterdir()):
        if not arm_dir.is_dir():
            continue
        kcsvs = sorted((arm_dir / "rank0").rglob("kernel_details.csv"))
        if not kcsvs:
            continue
        tasks = load_tasks(kcsvs[-1])
        steps = split_steps(tasks)
        if not steps:
            continue
        per_step = [analyze_step(st) for st in steps]
        keys = list(per_step[0]["buckets_ms"].keys())
        med_buckets = {k: round(statistics.median([s["buckets_ms"][k] for s in per_step]), 3) for k in keys}
        rec = {
            "n_steps": len(per_step),
            "wall_ms_med": round(statistics.median([s["wall_ms"] for s in per_step]), 3),
            "summed_ms_med": round(statistics.median([s["summed_ms"] for s in per_step]), 3),
            "closure_pct": round(statistics.median([s["closure_pct"] for s in per_step]), 2),
            "main_kernels": per_step[0]["main_kernels"],
            "hccl_count": per_step[0]["hccl_count"],
            "hccl_pure_exec_ms_med": round(statistics.median([s["hccl_pure_exec_ms"] for s in per_step]), 3),
            "buckets_ms": med_buckets,
        }
        summary[arm_dir.name] = rec
        print(f"[PIE] {arm_dir.name}: wall={rec['wall_ms_med']}ms (sum={rec['summed_ms_med']}ms, {rec['closure_pct']}%) | {med_buckets}", flush=True)

    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[PIE DONE] saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Parse CANN Level1 kernel_details.csv for all 13 profiled balance points (bal_ov1, bal_ov0, bal_oracle).

Cleanly separates:
- attn_all
- mhc_pre_post
- shared_experts (explicitly detecting whether before router [ov0/oracle] or inside parallel block [ov1])
- router_gating
- npu_moe_gmm (GroupedMatmul x 86)
- npu_moe_other (MoeInitRouting/SwiGLU/Finalize/Mask)
- cpu_moe_exposed_wait (main-stream idle gap >15us before post-join residual Add)
- moe_residual_add
- lm_head_and_embed
- inter_kernel_gap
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
            rows.append(dict(st=st, en=st + dur, dur=dur, sid=r["Stream ID"], tp=r["Type"], short=short_type(r["Type"])))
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
    wall_us = main[-1]["en"] - main[0]["st"]
    hc_idxs = [i for i, x in enumerate(main) if x["short"] == "HcPre"]

    b = collections.OrderedDict([
        ("attn_all", 0.0),
        ("mhc_pre_post", 0.0),
        ("shared_experts", 0.0),
        ("router_gating", 0.0),
        ("npu_moe_gmm", 0.0),
        ("npu_moe_other", 0.0),
        ("cpu_moe_exposed_wait", 0.0),
        ("moe_residual_add", 0.0),
        ("lm_head_and_embed", 0.0),
        ("inter_kernel_gap", 0.0),
    ])
    wait_gt50_layers = 0

    def add(idx, cat):
        t = main[idx]
        b[cat] += t["dur"]
        if idx > 0:
            gap = max(0.0, t["st"] - main[idx - 1]["en"])
            if cat == "moe_residual_add" and gap > 15.0:
                b["cpu_moe_exposed_wait"] += gap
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
            init_pos = next((k for k, x in enumerate(seg[:tail_split]) if "MoeInitRouting" in x["short"]), None)
            fin_pos = next((k for k, x in enumerate(seg[:tail_split]) if "MoeFinalizeRouting" in x["short"]), None)
            hcpost_pos = next((k for k in range(tail_split - 1, -1, -1) if seg[k]["short"] == "HcPost"), tail_split)

            # Shared experts before router (ov0/oracle) vs between router and MoeInitRouting (ov1)!
            # In ov1: router(MatMulV2 -> MoeGatingTopKHash) -> side_stream fork -> SharedExperts(QuantBatchMatmulV3 x2) -> mask -> MoeInitRouting
            shared_after_router_end = None
            if router_pos is not None and init_pos is not None:
                qmm_between = [k for k in range(router_pos + 1, init_pos) if seg[k]["short"] == "QuantBatchMatmulV3"]
                if qmm_between:
                    # Include surrounding DynamicQuant/SwiGlu/Clip around the two Shared Experts QuantBatchMatmulV3
                    shared_after_router_end = qmm_between[-1]
                    # Also check if any QuantBatchMatmulV3 appears after fin_pos
            last_comp = fin_pos if fin_pos is not None else (init_pos or 1)
            for k in range(last_comp + 1, hcpost_pos):
                if seg[k]["short"] in ("QuantBatchMatmulV3", "SwiGlu", "DynamicQuant", "ClipByValueV2", "ConcatD"):
                    last_comp = k
            join_pos = last_comp + 1
            if join_pos < hcpost_pos:
                w = max(0.0, seg[join_pos]["st"] - seg[last_comp]["en"])
                if w > 50.0:
                    wait_gt50_layers += 1

            # Determine gating end (before shared_after_router if ov1, else before init_pos)
            gate_end = (gating_pos + 1) if gating_pos is not None else (router_pos + 1 if router_pos is not None else 1)

            for k in range(tail_split):
                gidx = lo + k
                sh = seg[k]["short"]
                if sh in ("HcPre", "HcPost"):
                    add(gidx, "mhc_pre_post")
                elif router_pos is not None and k < router_pos:
                    add(gidx, "shared_experts")
                elif router_pos is not None and k < gate_end:
                    add(gidx, "router_gating")
                elif shared_after_router_end is not None and k <= shared_after_router_end:
                    add(gidx, "shared_experts")
                elif fin_pos is not None and k > fin_pos and k <= last_comp:
                    add(gidx, "shared_experts")
                elif k <= last_comp:
                    if sh == "GroupedMatmul":
                        add(gidx, "npu_moe_gmm")
                    else:
                        add(gidx, "npu_moe_other")
                else:
                    add(gidx, "moe_residual_add")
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
        "wait_gt50_layers": wait_gt50_layers,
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
        med_b = {k: round(statistics.median([s["buckets_ms"][k] for s in per_step]), 3) for k in keys}
        rec = {
            "n_steps": len(per_step),
            "wall_ms_med": round(statistics.median([s["wall_ms"] for s in per_step]), 3),
            "summed_ms_med": round(statistics.median([s["summed_ms"] for s in per_step]), 3),
            "closure_pct": round(statistics.median([s["closure_pct"] for s in per_step]), 2),
            "wait_gt50_layers_med": round(statistics.median([s["wait_gt50_layers"] for s in per_step]), 1),
            "buckets_ms": med_b,
        }
        summary[arm_dir.name] = rec
        print(
            f"[BAL PIE] {arm_dir.name:28s} | wall={rec['wall_ms_med']:6.3f}ms ({rec['closure_pct']:6.2f}%) | "
            f"gmm={med_b['npu_moe_gmm']:5.2f} sh={med_b['shared_experts']:4.2f} oth={med_b['npu_moe_other']:4.2f} "
            f"cpuW={med_b['cpu_moe_exposed_wait']:5.2f} (L>50us={rec['wait_gt50_layers_med']:4.1f}) "
            f"attn={med_b['attn_all']:5.2f} mhc={med_b['mhc_pre_post']:4.2f}",
            flush=True,
        )

    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[BAL PIE DONE] saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()

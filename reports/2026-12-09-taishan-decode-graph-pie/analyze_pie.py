"""Exact NPUGraph Operator-Level Pie Chart Analyzer for DeepSeek-V4-Flash TP2 Decode.

Parses CANN `kernel_details.csv` (from torch_npu.profiler Level1 + PipeUtilization)
and produces a 100% wall-clock closed breakdown (zero double-counting across streams)
for b1_1k, b1_4k, and b8_1k on both Rank 0 and Rank 1.
"""
import csv
import json
from pathlib import Path
import statistics
import sys


def load_tasks(kcsv: Path):
    rows = []
    with kcsv.open('r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            st = float(r['Start Time(us)'])
            dur = float(r['Duration(us)'] or 0.0)
            wt = float(r['Wait Time(us)'] or 0.0)
            aic_mte2 = float(r['aic_mte2_ratio']) if r.get('aic_mte2_ratio') not in (None, '', 'N/A') else None
            aic_mac = float(r['aic_mac_ratio']) if r.get('aic_mac_ratio') not in (None, '', 'N/A') else None
            rows.append(dict(
                st=st,
                en=st + dur,
                dur=dur,
                wt=wt,
                sid=r['Stream ID'],
                tp=r['Type'],
                nm=r['Name'],
                core=r['Accelerator Core'],
                mid=r['Model ID'],
                mte2=aic_mte2,
                mac=aic_mac,
            ))
    rows.sort(key=lambda x: (x['st'], x['en']))
    return rows


def split_steps(tasks):
    """Split into decode steps using AR[0..86] blocks (immune to >2ms CPU MoE waits at B=8)."""
    ar_idxs = [i for i, x in enumerate(tasks) if 'allReduce' in x['tp'] or 'allReduce' in x['nm']]
    # Each decode step has 87 AllReduces (1 Dense L0 + 43 MoE x 2 = 87)
    n_steps = len(ar_idxs) // 87
    steps = []
    for s in range(n_steps):
        first_ar = ar_idxs[s * 87]
        last_ar = ar_idxs[s * 87 + 86]
        # Include tasks shortly before first_ar (<= 300 us) and shortly after last_ar (<= 1500 us)
        t_lo = tasks[first_ar]['st'] - 300.0
        t_hi = tasks[last_ar]['en'] + 1500.0
        lo = first_ar
        while lo > 0 and tasks[lo - 1]['st'] >= t_lo and (tasks[lo]['st'] - tasks[lo - 1]['en'] < 150.0):
            lo -= 1
        hi = last_ar
        seen_lm = False
        while hi + 1 < len(tasks) and tasks[hi + 1]['st'] <= t_hi:
            if seen_lm and tasks[hi + 1]['st'] - tasks[hi]['en'] > 80.0:
                break
            hi += 1
            if 'MatMulV2' in tasks[hi]['tp'] and tasks[hi]['dur'] > 100.0:
                seen_lm = True
            elif seen_lm and 'Cast' in tasks[hi]['tp']:
                break
        steps.append(tasks[lo:hi + 1])
    return steps


def extract_graph_window(step_tasks):
    return step_tasks, (0, len(step_tasks) - 1)


def analyze_graph_step(g_tasks):
    """Attribute 100% of wall-clock time on the main timeline (Main Stream + HCCL) without double-counting."""
    from collections import Counter
    sid_counts = Counter(x['sid'] for x in g_tasks if x['sid'] != 'N/A')
    main_sid = sid_counts.most_common(1)[0][0]
    main_tasks = [x for x in g_tasks if x['sid'] in (main_sid, 'N/A')]
    side_tasks = [x for x in g_tasks if x['sid'] not in (main_sid, 'N/A')]

    ar_idxs = [i for i, x in enumerate(main_tasks) if 'allReduce' in x['tp'] or 'allReduce' in x['nm']]
    wall_us = main_tasks[-1]['en'] - main_tasks[0]['st']

    # Walk sequentially along main_tasks so every microsecond (kernel dur + inter-kernel gap)
    # is assigned to EXACTLY ONE category, summing to 100.0% of wall_us.
    buckets = {
        'attn_proj_bmm': 0.0,        # Attention Q/K/V/O projections + BatchMatMulV2 + Attn RmsNorm/DynQuant
        'attn_compress_sparse': 0.0, # C128 Compressor + QuantLightningIndexer + SparseAttnSharedkv
        'attn_rope_kv_misc': 0.0,    # RoPE + KV IndexPut/Gather/Index/Cast/Broadcast
        'mhc_pre_post': 0.0,         # HcPre + HcPost + _hc_head_kernel (DeepSeek-V4 mHC)
        'shared_experts': 0.0,       # Shared Experts (serial before router!)
        'router_gating': 0.0,        # Router MatMul + MoeGatingTopKHash + Index
        'npu_resident_moe': 0.0,     # Main-stream NPU K=64 MoE (mask + InitRouting + GMMx2 + SwiGLU + Finalize)
        'cpu_moe_exposed_wait': 0.0, # Pure idle wait on main_stream waiting for side_stream CPU MoE to join
        'moe_residual_add': 0.0,     # Post-join Add + Muls + Add
        'hccl_allreduce_exec': 0.0,  # Pure hcom_allReduce_ duration
        'hccl_sync_gap': 0.0,        # Cross-stream barrier gaps immediately before/after hcom_allReduce_
        'dense_l0_and_embed': 0.0,   # Pre-AR[0] / Layer 0 dense FFN before first MoE layer
        'lm_head_tail': 0.0,         # Final HcPost + _hc_head + RmsNorm + LM Head MatMul + Cast
        'other_inter_kernel_gap': 0.0,
    }
    kernel_counts = {k: 0 for k in buckets}

    # Determine phase of each interval between consecutive AllReduces:
    # In DeepSeek-V4-Flash:
    #   Before AR[0]: Embed + L0 Attention
    #   AR[0]..AR[1]: L0 Dense FFN
    #   For each MoE layer (43 layers, AR indices 1..86):
    #     odd AR[2k+1] .. even AR[2k+2]: Attention block (mHC + Attn)
    #     even AR[2k+2] .. odd AR[2k+3]: MoE block (mHC + Shared Experts + Router + NPU/CPU MoE + Residual)
    #   After last AR (AR[86]): Final mHC head + RmsNorm + LM Head
    # Verify programmatically by checking whether 'GroupedMatmul' appears in each AR-to-AR segment!
    seg_is_moe = {}
    for idx in range(len(ar_idxs) - 1):
        seg = main_tasks[ar_idxs[idx] + 1:ar_idxs[idx + 1]]
        seg_is_moe[idx] = any('GroupedMatmul' in x['tp'] for x in seg)

    # Identify dense FFN segment (between AR[0] and AR[1], has SwiGlu/QuantBatchMatmul but no GroupedMatmul and no SparseAttn)
    # Build per-task label
    # First handle tasks BEFORE AR[0]
    first_ar = ar_idxs[0]
    last_ar = ar_idxs[-1]

    def assign_task(idx, cat):
        t = main_tasks[idx]
        buckets[cat] += t['dur']
        kernel_counts[cat] += 1
        if idx > 0:
            gap = max(0.0, t['st'] - main_tasks[idx - 1]['en'])
            if 'allReduce' in t['tp'] or 'allReduce' in main_tasks[idx - 1]['tp']:
                buckets['hccl_sync_gap'] += gap
            elif cat == 'moe_residual_add' and gap > 15.0:
                # This is the exact side_stream join wait for CPU MoE!
                buckets['cpu_moe_exposed_wait'] += gap
            elif cat in ('attn_proj_bmm', 'attn_compress_sparse', 'attn_rope_kv_misc',
                         'mhc_pre_post', 'shared_experts', 'router_gating', 'npu_resident_moe',
                         'dense_l0_and_embed', 'lm_head_tail'):
                # Small 0-5us launch/dispatch gaps inside a block vs big gaps
                if gap <= 12.0:
                    buckets['other_inter_kernel_gap'] += gap
                else:
                    buckets['other_inter_kernel_gap'] += gap
            else:
                buckets['other_inter_kernel_gap'] += gap

    # Track per-layer CPU MoE total wall (NPU MoE + exposed wait) across 43 MoE layers
    moe_layer_npu_us = []
    moe_layer_wait_us = []
    moe_layer_shared_us = []
    attn_layer_us = []

    # 1) Pre-AR[0] (Embedding + L0 Attention)
    for i in range(0, first_ar):
        tp = main_tasks[i]['tp']
        if 'HcPre' in tp or 'HcPost' in tp:
            assign_task(i, 'mhc_pre_post')
        elif 'Compressor' in tp or 'SparseAttn' in tp or 'LightningIndexer' in tp:
            assign_task(i, 'attn_compress_sparse')
        elif any(k in tp for k in ('QuantBatchMatmul', 'BatchMatMul', 'MatMulV2', 'RmsNorm', 'DynamicQuant')):
            assign_task(i, 'attn_proj_bmm')
        elif any(k in tp for k in ('Rotary', 'IndexPut', 'Gather', 'Index', 'Broadcast', 'Cast', 'Neg', 'Fill')):
            assign_task(i, 'attn_rope_kv_misc')
        else:
            assign_task(i, 'dense_l0_and_embed')

    # 2) All AR-to-AR segments
    for seg_idx in range(len(ar_idxs)):
        ai = ar_idxs[seg_idx]
        assign_task(ai, 'hccl_allreduce_exec')
        if seg_idx == len(ar_idxs) - 1:
            break
        lo = ai + 1
        hi = ar_idxs[seg_idx + 1]
        seg = main_tasks[lo:hi]

        if seg_is_moe.get(seg_idx, False):
            # MoE segment: mHC -> Shared Experts -> Router -> NPU Resident MoE -> (CPU wait) -> Residual Add
            # Find key anchors inside this MoE segment:
            # - router_start: MatMulV2_98371 (router gate linear)
            # - moe_start: first Cast/ZerosLike/SelectV2/MoeInitRoutingV3 after MoeGatingTopKHash / Index
            # - moe_end: MoeFinalizeRoutingV2
            router_pos = None
            gating_pos = None
            finalize_pos = None
            for k, t in enumerate(seg):
                if router_pos is None and 'MatMulV2' in t['tp']:
                    router_pos = k
                if 'MoeGatingTopK' in t['tp']:
                    gating_pos = k
                if 'MoeFinalizeRouting' in t['tp']:
                    finalize_pos = k
            # Routing index ops immediately after MoeGatingTopK (2 Index ops)
            moe_start = (gating_pos + 1) if gating_pos is not None else (router_pos + 1 if router_pos is not None else 0)
            while moe_start < len(seg) and seg[moe_start]['tp'].startswith('Index_'):
                moe_start += 1

            # Record per-layer stats
            if router_pos is not None and finalize_pos is not None:
                # Shared experts: from first non-mHC task to router_pos-1
                se_lo = 0
                while se_lo < router_pos and ('HcPre' in seg[se_lo]['tp'] or 'HcPost' in seg[se_lo]['tp']):
                    se_lo += 1
                if se_lo < router_pos:
                    moe_layer_shared_us.append(seg[router_pos - 1]['en'] - seg[se_lo]['st'])
                moe_layer_npu_us.append(seg[finalize_pos]['en'] - seg[moe_start]['st'])
                if finalize_pos + 1 < len(seg):
                    moe_layer_wait_us.append(max(0.0, seg[finalize_pos + 1]['st'] - seg[finalize_pos]['en']))

            for k, t in enumerate(seg):
                gidx = lo + k
                tp = t['tp']
                if k < (router_pos or 0) and ('HcPre' in tp or 'HcPost' in tp):
                    assign_task(gidx, 'mhc_pre_post')
                elif router_pos is not None and k < router_pos:
                    assign_task(gidx, 'shared_experts')
                elif router_pos is not None and k < moe_start:
                    assign_task(gidx, 'router_gating')
                elif finalize_pos is not None and k <= finalize_pos:
                    assign_task(gidx, 'npu_resident_moe')
                else:
                    assign_task(gidx, 'moe_residual_add')
        else:
            # Check if this is Dense Layer 0 FFN (no SparseAttn / Compressor / BatchMatMul)
            is_attn = any(('SparseAttn' in x['tp'] or 'Compressor' in x['tp'] or 'BatchMatMul' in x['tp'] or 'Rotary' in x['tp']) for x in seg)
            if not is_attn:
                for k, t in enumerate(seg):
                    tp = t['tp']
                    if 'HcPre' in tp or 'HcPost' in tp:
                        assign_task(lo + k, 'mhc_pre_post')
                    else:
                        assign_task(lo + k, 'dense_l0_and_embed')
            else:
                # Attention segment: mHC -> Attention
                attn_lo = 0
                while attn_lo < len(seg) and ('HcPre' in seg[attn_lo]['tp'] or 'HcPost' in seg[attn_lo]['tp']):
                    attn_lo += 1
                if attn_lo < len(seg):
                    attn_layer_us.append(seg[-1]['en'] - seg[attn_lo]['st'])
                for k, t in enumerate(seg):
                    tp = t['tp']
                    if k < attn_lo:
                        assign_task(lo + k, 'mhc_pre_post')
                    elif 'Compressor' in tp or 'SparseAttn' in tp or 'LightningIndexer' in tp:
                        assign_task(lo + k, 'attn_compress_sparse')
                    elif any(kw in tp for kw in ('QuantBatchMatmul', 'BatchMatMul', 'MatMulV2', 'RmsNorm', 'DynamicQuant')):
                        assign_task(lo + k, 'attn_proj_bmm')
                    else:
                        assign_task(lo + k, 'attn_rope_kv_misc')

    # 3) Tail after last AR (Final HcPost + _hc_head + RmsNorm + LM Head)
    for i in range(last_ar + 1, len(main_tasks)):
        tp = main_tasks[i]['tp']
        if 'HcPost' in tp or '_hc_head' in tp:
            assign_task(i, 'mhc_pre_post')
        else:
            assign_task(i, 'lm_head_tail')

    summed_us = sum(buckets.values())
    # Note: slight negative overlaps (-0.2 us between back-to-back kernels) explain tiny <0.2% diff
    return dict(
        wall_ms=wall_us / 1e3,
        summed_ms=summed_us / 1e3,
        n_main_tasks=len(main_tasks),
        n_side_tasks=len(side_tasks),
        n_ar=len(ar_idxs),
        n_moe_layers=len(moe_layer_npu_us),
        n_attn_layers=len(attn_layer_us),
        buckets_ms={k: v / 1e3 for k, v in buckets.items()},
        kernel_counts=kernel_counts,
        moe_layer_npu_med_us=statistics.median(moe_layer_npu_us) if moe_layer_npu_us else 0.0,
        moe_layer_wait_med_us=statistics.median(moe_layer_wait_us) if moe_layer_wait_us else 0.0,
        moe_layer_wait_sum_ms=sum(moe_layer_wait_us) / 1e3,
        moe_layer_npu_sum_ms=sum(moe_layer_npu_us) / 1e3,
        moe_layer_wait_gt50_cnt=sum(1 for w in moe_layer_wait_us if w > 50.0),
        moe_layer_wait_lt10_cnt=sum(1 for w in moe_layer_wait_us if w < 10.0),
        moe_layer_shared_sum_ms=sum(moe_layer_shared_us) / 1e3,
        attn_layer_med_us=statistics.median(attn_layer_us) if attn_layer_us else 0.0,
    )


def summarize_profile(prof_dir: Path, label: str):
    kcsv = next(prof_dir.rglob('kernel_details.csv'))
    tasks = load_tasks(kcsv)
    steps = split_steps(tasks)
    step_res = []
    for s in steps:
        gt, _ = extract_graph_window(s)
        if gt:
            step_res.append(analyze_graph_step(gt))

    # Median across captured steps
    med_wall = statistics.median(r['wall_ms'] for r in step_res)
    keys = list(step_res[0]['buckets_ms'].keys())
    med_buckets = {k: round(statistics.median(r['buckets_ms'][k] for r in step_res), 3) for k in keys}
    sum_med = sum(med_buckets.values())

    print(f"\n{'='*86}")
    print(f"[{label}] steps={len(step_res)} | Graph wall_ms={[round(r['wall_ms'], 2) for r in step_res]} (med={med_wall:.3f} ms, sum={sum_med:.3f} ms)")
    print(f"  main_tasks/step={step_res[0]['n_main_tasks']} | AR/step={step_res[0]['n_ar']} | MoE layers={step_res[0]['n_moe_layers']} | wait>50us layers={statistics.median(r['moe_layer_wait_gt50_cnt'] for r in step_res):.0f}/43 | wait<10us layers={statistics.median(r['moe_layer_wait_lt10_cnt'] for r in step_res):.0f}/43")
    print(f"{'='*86}")
    print(f"  {'Category':<26} | {'ms/step':>8} | {'% Graph':>7} | {'Kernels':>7} | Notes")
    print(f"  {'-'*80}")
    order = [
        ('attn_proj_bmm', 'Attention Q/K/V/O + BMM + Norm/Quant'),
        ('attn_compress_sparse', 'C128 Compressor + Indexer + SparseAttn'),
        ('attn_rope_kv_misc', 'Attention RoPE + KV IndexPut/Gather/Cast'),
        ('mhc_pre_post', 'DeepSeek-V4 mHC (HcPre + HcPost x2/layer)'),
        ('shared_experts', 'Shared Experts (SERIAL before router!)'),
        ('router_gating', 'Router Gate + TopKHash + Index'),
        ('npu_resident_moe', 'NPU K=64 MoE (overlapped with CPU on side_stream)'),
        ('cpu_moe_exposed_wait', 'Main-stream IDLE WAIT for CPU MoE join'),
        ('moe_residual_add', 'Post-join Add + Muls + Add'),
        ('hccl_allreduce_exec', 'HCCL AllReduce pure device exec (87/step)'),
        ('hccl_sync_gap', 'HCCL pre/post cross-stream sync gaps'),
        ('dense_l0_and_embed', 'Layer 0 Dense FFN + Embedding'),
        ('lm_head_tail', 'Final RmsNorm + LM Head MatMul + Cast'),
        ('other_inter_kernel_gap', 'Inter-kernel launch/dispatch gaps (~3,300 ops)'),
    ]
    for k, note in order:
        v = med_buckets[k]
        pct = 100.0 * v / med_wall if med_wall > 0 else 0.0
        kc = step_res[0]['kernel_counts'][k]
        print(f"  {k:<26} | {v:8.3f} | {pct:6.2f}% | {kc:7d} | {note}")

    # Aggregated high-level pie
    attn_tot = med_buckets['attn_proj_bmm'] + med_buckets['attn_compress_sparse'] + med_buckets['attn_rope_kv_misc']
    hccl_tot = med_buckets['hccl_allreduce_exec'] + med_buckets['hccl_sync_gap']
    moe_wall_tot = med_buckets['npu_resident_moe'] + med_buckets['cpu_moe_exposed_wait'] + med_buckets['moe_residual_add']
    print(f"  {'-'*80}")
    print(f"  [SUMMARY] Attention Total   = {attn_tot:6.3f} ms ({100*attn_tot/med_wall:5.1f}%)")
    print(f"  [SUMMARY] MoE Parallel Span = {moe_wall_tot:6.3f} ms ({100*moe_wall_tot/med_wall:5.1f}%) [NPU K64={med_buckets['npu_resident_moe']:.2f} + CPU-exposed-wait={med_buckets['cpu_moe_exposed_wait']:.2f} + Add={med_buckets['moe_residual_add']:.2f}]")
    print(f"  [SUMMARY] HCCL Total (Exec+Sync) = {hccl_tot:6.3f} ms ({100*hccl_tot/med_wall:5.1f}%) [Exec={med_buckets['hccl_allreduce_exec']:.2f} + SyncGap={med_buckets['hccl_sync_gap']:.2f}]")
    print(f"  [SUMMARY] mHC (HcPre+HcPost)= {med_buckets['mhc_pre_post']:6.3f} ms ({100*med_buckets['mhc_pre_post']/med_wall:5.1f}%)")
    print(f"  [SUMMARY] Shared Experts    = {med_buckets['shared_experts']:6.3f} ms ({100*med_buckets['shared_experts']/med_wall:5.1f}%)  <-- SERIAL, hideable behind CPU wait!")
    print(f"  [SUMMARY] Router + Dense0 + LMHead = {med_buckets['router_gating']+med_buckets['dense_l0_and_embed']+med_buckets['lm_head_tail']:6.3f} ms")
    print(f"  [SUMMARY] Other Launch Gaps = {med_buckets['other_inter_kernel_gap']:6.3f} ms ({100*med_buckets['other_inter_kernel_gap']/med_wall:5.1f}%)")
    return dict(
        label=label,
        wall_ms_steps=[round(r['wall_ms'], 3) for r in step_res],
        wall_ms_med=round(med_wall, 3),
        buckets_ms=med_buckets,
        attn_total_ms=round(attn_tot, 3),
        hccl_total_ms=round(hccl_tot, 3),
        moe_parallel_span_ms=round(moe_wall_tot, 3),
        moe_wait_gt50_layers=round(statistics.median(r['moe_layer_wait_gt50_cnt'] for r in step_res), 1),
        moe_wait_lt10_layers=round(statistics.median(r['moe_layer_wait_lt10_cnt'] for r in step_res), 1),
    )


def main():
    run_dir = Path(sys.argv[1])
    prof_out = run_dir / 'prof_out'
    out = {}
    for tag in ('b1_1k', 'b1_4k', 'b8_1k'):
        for rk in ('rank0', 'rank1'):
            p = prof_out / tag / rk
            if p.exists():
                out[f'{tag}_{rk}'] = summarize_profile(p, f'{tag} ({rk})')
    (run_dir / 'pie-analysis.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

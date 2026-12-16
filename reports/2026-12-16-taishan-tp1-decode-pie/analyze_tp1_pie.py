"""Single-Card (TP1) NPUGraph Operator-Level Pie Chart & Exact-Shape Analyzer.

1. Parses CANN `kernel_details.csv` for TP1 `b1_1k` & `b8_1k` (0 AllReduce! Splits steps
   via HcPre 86-call blocks + LM Head tail) with 100% wall-clock closed attribution.
2. Parses `b1_1k_shapes` / `b8_1k_shapes` (1-step eager with record_shapes=True) to extract
   exact Input Shapes, Data Types, Formats, Output Shapes, and Block Num per operator class.
"""
import collections
import csv
import json
from pathlib import Path
import statistics
import sys


def _f(v):
    if v in (None, '', 'N/A'):
        return None
    try:
        return float(v)
    except Exception:
        return None


def short_type(tp: str, nm: str) -> str:
    if 'QuantBatchMatmulV3' in tp:
        return 'QuantBatchMatmulV3'
    if 'GroupedMatmul' in tp:
        return 'GroupedMatmul'
    if 'BatchMatMulV2' in tp:
        return 'BatchMatMulV2'
    if 'MatMulV2' in tp:
        return 'MatMulV2'
    if 'SparseAttnSharedkv' in tp:
        return 'SparseAttnSharedkv'
    if 'QuantLightningIndexer' in tp:
        return 'QuantLightningIndexer'
    if 'Compressor' in tp:
        return 'Compressor'
    if 'HcPre' in tp:
        return 'HcPre'
    if 'HcPost' in tp:
        return 'HcPost'
    if 'InplacePartialRotaryMul' in tp:
        return 'InplacePartialRotaryMul'
    if 'RmsNorm' in tp:
        return 'RmsNorm'
    if 'DynamicQuant' in tp:
        return 'DynamicQuant'
    if 'MoeInitRouting' in tp:
        return 'MoeInitRoutingV3'
    if 'MoeFinalizeRouting' in tp:
        return 'MoeFinalizeRoutingV2'
    if 'MoeGatingTopK' in tp:
        return 'MoeGatingTopKHash'
    if 'DequantSwigluQuant' in tp:
        return 'DequantSwigluQuant'
    return tp.split('_')[0] if '_' in tp else tp


def load_tasks(kcsv: Path):
    rows = []
    with kcsv.open('r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            st = float(r['Start Time(us)'])
            dur = float(r['Duration(us)'] or 0.0)
            rows.append(dict(
                st=st,
                en=st + dur,
                dur=dur,
                sid=r['Stream ID'],
                tp=r['Type'],
                short=short_type(r['Type'], r['Name']),
                nm=r['Name'],
                core=r['Accelerator Core'],
                blk=r.get('Block Num', ''),
                in_shapes=r.get('Input Shapes', 'N/A'),
                in_dtypes=r.get('Input Data Types', 'N/A'),
                in_fmts=r.get('Input Formats', 'N/A'),
                out_shapes=r.get('Output Shapes', 'N/A'),
                aic_mac=_f(r.get('aic_mac_ratio')),
                aic_mte2=_f(r.get('aic_mte2_ratio')),
                aic_scalar=_f(r.get('aic_scalar_ratio')),
                aiv_vec=_f(r.get('aiv_vec_ratio')),
                aiv_mte2=_f(r.get('aiv_mte2_ratio')),
                aiv_scalar=_f(r.get('aiv_scalar_ratio')),
            ))
    rows.sort(key=lambda x: (x['st'], x['en']))
    return rows


def split_tp1_steps(tasks):
    """Split TP1 NPUGraph steps via HcPre anchors (86 HcPre per 43-layer DSV4 step)."""
    hc_idxs = [i for i, x in enumerate(tasks) if x['short'] == 'HcPre']
    n_steps = len(hc_idxs) // 86
    steps = []
    for s in range(n_steps):
        first_hc = hc_idxs[s * 86]
        last_hc = hc_idxs[s * 86 + 85]
        # Walk backwards up to 500 us to catch Embed + Layer 0 Attention before first HcPre if any
        lo = first_hc
        while lo > 0 and (tasks[lo]['st'] - tasks[lo - 1]['en'] < 200.0) and (tasks[first_hc]['st'] - tasks[lo - 1]['st'] < 800.0):
            lo -= 1
        # Walk forwards after last HcPre through MoE + HcPost + LM Head MatMulV2 (>100us)
        hi = last_hc
        seen_lm = False
        while hi + 1 < len(tasks) and (tasks[hi + 1]['st'] - tasks[last_hc]['en'] < 4000.0):
            if seen_lm and (tasks[hi + 1]['st'] - tasks[hi]['en'] > 80.0):
                break
            hi += 1
            if tasks[hi]['short'] == 'MatMulV2' and tasks[hi]['dur'] > 100.0:
                seen_lm = True
            elif seen_lm and tasks[hi]['short'] == 'Cast':
                break
        steps.append(tasks[lo:hi + 1])
    return steps


def analyze_tp1_step(step_tasks):
    sid_counts = collections.Counter(x['sid'] for x in step_tasks if x['sid'] != 'N/A')
    main_sid = sid_counts.most_common(1)[0][0]
    main_tasks = [x for x in step_tasks if x['sid'] == main_sid]
    side_tasks = [x for x in step_tasks if x['sid'] != main_sid]
    wall_us = main_tasks[-1]['en'] - main_tasks[0]['st']

    # Segment main_tasks by HcPre occurrences (each layer has 2 HcPre: Attn block & MoE/Dense block)
    hc_idxs = [i for i, x in enumerate(main_tasks) if x['short'] == 'HcPre']
    buckets = collections.OrderedDict([
        ('attn_proj_bmm', 0.0),
        ('attn_compress_sparse', 0.0),
        ('attn_rope_kv_misc', 0.0),
        ('mhc_pre_post', 0.0),
        ('shared_experts', 0.0),
        ('router_gating', 0.0),
        ('npu_resident_moe', 0.0),
        ('cpu_moe_exposed_wait', 0.0),
        ('moe_residual_add', 0.0),
        ('dense_l0_and_embed', 0.0),
        ('lm_head_tail', 0.0),
        ('other_inter_kernel_gap', 0.0),
    ])
    counts = {k: 0 for k in buckets}

    def add_task(idx, cat):
        t = main_tasks[idx]
        buckets[cat] += t['dur']
        counts[cat] += 1
        if idx > 0:
            gap = max(0.0, t['st'] - main_tasks[idx - 1]['en'])
            if cat == 'moe_residual_add' and gap > 15.0:
                buckets['cpu_moe_exposed_wait'] += gap
            else:
                buckets['other_inter_kernel_gap'] += gap

    # Pre first HcPre
    for i in range(0, hc_idxs[0] if hc_idxs else len(main_tasks)):
        add_task(i, 'dense_l0_and_embed')

    wait_gt50 = 0
    wait_lt10 = 0
    moe_layers = 0

    for seg_i, lo in enumerate(hc_idxs):
        hi = hc_idxs[seg_i + 1] if seg_i + 1 < len(hc_idxs) else len(main_tasks)
        seg = main_tasks[lo:hi]
        is_moe = any(x['short'] == 'GroupedMatmul' for x in seg)
        is_attn = any(x['short'] in ('SparseAttnSharedkv', 'Compressor', 'BatchMatMulV2', 'InplacePartialRotaryMul') for x in seg)

        # In the very last segment, split off tail after final HcPost
        tail_split = len(seg)
        if seg_i == len(hc_idxs) - 1:
            for k in range(len(seg) - 1, -1, -1):
                if seg[k]['short'] == 'HcPost':
                    tail_split = k + 1
                    break

        if is_moe:
            moe_layers += 1
            router_pos = next((k for k, x in enumerate(seg[:tail_split]) if x['short'] == 'MatMulV2'), None)
            gating_pos = next((k for k, x in enumerate(seg[:tail_split]) if x['short'] == 'MoeGatingTopKHash'), None)
            finalize_pos = next((k for k, x in enumerate(seg[:tail_split]) if x['short'] == 'MoeFinalizeRoutingV2'), None)
            hcpost_pos = next((k for k in range(tail_split - 1, -1, -1) if seg[k]['short'] == 'HcPost'), tail_split)

            # With KT_OVERLAP_SHARED_EXPERTS=1, Shared Experts runs AFTER router/side-stream fork (alongside NPU K=32 MoE)!
            # Detect whether Shared Experts QuantBatchMatmulV3 appears before or after router_pos.
            moe_start = (gating_pos + 1) if gating_pos is not None else (router_pos + 1 if router_pos is not None else 1)
            while moe_start < tail_split and seg[moe_start]['short'] == 'Index':
                moe_start += 1

            # Check wait gap between end of NPU MoE (or Shared Experts if after MoE) and post-join Add/Muls
            # Find post-join residual add: first Add after finalize_pos (and after last QuantBatchMatmulV3 in this seg)
            last_compute = finalize_pos if finalize_pos is not None else moe_start
            for k in range(last_compute + 1, hcpost_pos):
                if seg[k]['short'] in ('QuantBatchMatmulV3', 'SwiGlu', 'DynamicQuant', 'ClipByValueV2', 'ConcatD'):
                    last_compute = k
            join_pos = last_compute + 1
            if join_pos < hcpost_pos:
                w = max(0.0, seg[join_pos]['st'] - seg[last_compute]['en'])
                if w > 50.0:
                    wait_gt50 += 1
                elif w < 10.0:
                    wait_lt10 += 1

            for k in range(tail_split):
                gidx = lo + k
                sh = seg[k]['short']
                if sh in ('HcPre', 'HcPost'):
                    add_task(gidx, 'mhc_pre_post')
                elif router_pos is not None and k < router_pos:
                    add_task(gidx, 'shared_experts')
                elif router_pos is not None and k < moe_start:
                    add_task(gidx, 'router_gating')
                elif k <= last_compute:
                    # Distinguish shared experts if placed inside parallel block (after finalize_pos or before MoeInitRouting)
                    if finalize_pos is not None and k > finalize_pos:
                        add_task(gidx, 'shared_experts')
                    else:
                        add_task(gidx, 'npu_resident_moe')
                else:
                    add_task(gidx, 'moe_residual_add')
        elif is_attn:
            for k in range(tail_split):
                gidx = lo + k
                sh = seg[k]['short']
                if sh in ('HcPre', 'HcPost'):
                    add_task(gidx, 'mhc_pre_post')
                elif sh in ('Compressor', 'SparseAttnSharedkv', 'QuantLightningIndexer'):
                    add_task(gidx, 'attn_compress_sparse')
                elif sh in ('QuantBatchMatmulV3', 'BatchMatMulV2', 'MatMulV2', 'RmsNorm', 'DynamicQuant'):
                    add_task(gidx, 'attn_proj_bmm')
                else:
                    add_task(gidx, 'attn_rope_kv_misc')
        else:
            for k in range(tail_split):
                gidx = lo + k
                sh = seg[k]['short']
                if sh in ('HcPre', 'HcPost'):
                    add_task(gidx, 'mhc_pre_post')
                else:
                    add_task(gidx, 'dense_l0_and_embed')

        for k in range(tail_split, len(seg)):
            add_task(lo + k, 'lm_head_tail')

    return dict(
        wall_ms=wall_us / 1e3,
        summed_ms=sum(buckets.values()) / 1e3,
        n_main=len(main_tasks),
        n_side=len(side_tasks),
        moe_layers=moe_layers,
        wait_gt50=wait_gt50,
        wait_lt10=wait_lt10,
        buckets_ms={k: v / 1e3 for k, v in buckets.items()},
        counts=counts,
    )


def aggregate_kernels(steps):
    n = len(steps)
    agg = collections.defaultdict(lambda: dict(cnt=0, dur=0.0, mac=[], cm2=[], csc=[], vec=[], vm2=[], vsc=[], cores=collections.Counter()))
    for st in steps:
        for t in st:
            rec = agg[t['short']]
            rec['cnt'] += 1
            rec['dur'] += t['dur']
            rec['cores'][t['core']] += 1
            if t['aic_mac'] is not None: rec['mac'].append(t['aic_mac'])
            if t['aic_mte2'] is not None: rec['cm2'].append(t['aic_mte2'])
            if t['aic_scalar'] is not None: rec['csc'].append(t['aic_scalar'])
            if t['aiv_vec'] is not None: rec['vec'].append(t['aiv_vec'])
            if t['aiv_mte2'] is not None: rec['vm2'].append(t['aiv_mte2'])
            if t['aiv_scalar'] is not None: rec['vsc'].append(t['aiv_scalar'])
    out = []
    for k, v in sorted(agg.items(), key=lambda x: -x[1]['dur']):
        def avg(lst): return round(sum(lst) / len(lst), 3) if lst else None
        out.append(dict(
            op=k,
            core=v['cores'].most_common(1)[0][0],
            cnt_per_step=round(v['cnt'] / n, 1),
            ms_per_step=round(v['dur'] / 1000.0 / n, 3),
            avg_us=round(v['dur'] / v['cnt'], 2),
            aic_mac=avg(v['mac']),
            aic_mte2=avg(v['cm2']),
            aic_scalar=avg(v['csc']),
            aiv_vec=avg(v['vec']),
            aiv_mte2=avg(v['vm2']),
            aiv_scalar=avg(v['vsc']),
        ))
    return out


def extract_shapes(kcsv: Path):
    rows = load_tasks(kcsv)
    by_sig = collections.defaultdict(lambda: dict(cnt=0, dur=0.0, cm2=[], csc=[], mac=[], vec=[], vm2=[], blk=set()))
    for r in rows:
        sig = (r['short'], r['core'], r['in_shapes'], r['in_dtypes'], r['in_fmts'], r['out_shapes'])
        rec = by_sig[sig]
        rec['cnt'] += 1
        rec['dur'] += r['dur']
        if r['blk']: rec['blk'].add(r['blk'])
        if r['aic_mte2'] is not None: rec['cm2'].append(r['aic_mte2'])
        if r['aic_scalar'] is not None: rec['csc'].append(r['aic_scalar'])
        if r['aic_mac'] is not None: rec['mac'].append(r['aic_mac'])
        if r['aiv_vec'] is not None: rec['vec'].append(r['aiv_vec'])
        if r['aiv_mte2'] is not None: rec['vm2'].append(r['aiv_mte2'])
    out = []
    for (op, core, in_s, in_d, in_f, out_s), v in sorted(by_sig.items(), key=lambda x: -x[1]['dur']):
        def avg(lst): return round(sum(lst) / len(lst), 3) if lst else None
        out.append(dict(
            op=op, core=core, cnt=v['cnt'], tot_ms=round(v['dur'] / 1e3, 3), avg_us=round(v['dur'] / v['cnt'], 2),
            blk=sorted(v['blk']), in_shapes=in_s, in_dtypes=in_d, in_fmts=in_f, out_shapes=out_s,
            aic_mac=avg(v['mac']), aic_mte2=avg(v['cm2']), aic_scalar=avg(v['csc']),
            aiv_vec=avg(v['vec']), aiv_mte2=avg(v['vm2']),
        ))
    return out


def main():
    run_dir = Path(sys.argv[1])
    csv_root = run_dir / 'prof_csv'
    report = {}

    for tag in ('b1_1k', 'b8_1k'):
        kcsv = csv_root / tag / 'rank0' / 'kernel_details.csv'
        if not kcsv.is_file():
            continue
        tasks = load_tasks(kcsv)
        steps = split_tp1_steps(tasks)
        res = [analyze_tp1_step(s) for s in steps]
        med_wall = statistics.median(r['wall_ms'] for r in res)
        keys = list(res[0]['buckets_ms'].keys())
        med_b = {k: round(statistics.median(r['buckets_ms'][k] for r in res), 3) for k in keys}
        kernels = aggregate_kernels(steps)
        report[tag] = dict(
            steps=len(res),
            wall_ms_steps=[round(r['wall_ms'], 3) for r in res],
            wall_ms_med=round(med_wall, 3),
            summed_ms_med=round(sum(med_b.values()), 3),
            wait_gt50_layers=round(statistics.median(r['wait_gt50'] for r in res), 1),
            buckets_ms=med_b,
            top_kernels=kernels[:25],
        )
        print(f"\n{'='*90}\n[TP1 {tag}] steps={len(res)} wall_ms={report[tag]['wall_ms_steps']} (med={med_wall:.3f} ms, sum={sum(med_b.values()):.3f} ms) | wait>50us={report[tag]['wait_gt50_layers']}/43\n{'='*90}")
        for k, v in med_b.items():
            print(f"  {k:<26s}: {v:7.3f} ms ({100*v/med_wall:5.1f}%) | kernels={res[0]['counts'][k]}")
        print(f"  --- Top 18 Kernels ({tag}) ---")
        for ko in kernels[:18]:
            print(f"  {ko['op']:<24s} {ko['core']:<14s} cnt={ko['cnt_per_step']:5.1f} ms={ko['ms_per_step']:6.3f} avg={ko['avg_us']:6.1f}us | mac={ko['aic_mac']} cm2={ko['aic_mte2']} csc={ko['aic_scalar']} | vec={ko['aiv_vec']} vm2={ko['aiv_mte2']}")

    for tag in ('b1_1k_shapes', 'b8_1k_shapes'):
        kcsv = csv_root / tag / 'rank0' / 'kernel_details.csv'
        if not kcsv.is_file():
            continue
        shapes = extract_shapes(kcsv)
        report[tag] = shapes[:60]
        print(f"\n{'='*90}\n[TP1 {tag}] Exact Shapes (Top 30 by total ms)\n{'='*90}")
        for s in shapes[:30]:
            print(f"  {s['op']:<22s} cnt={s['cnt']:3d} tot={s['tot_ms']:6.3f}ms avg={s['avg_us']:6.1f}us blk={s['blk']} | cm2={s['aic_mte2']} csc={s['aic_scalar']} | in={s['in_shapes']} ({s['in_dtypes']}) -> out={s['out_shapes']}")

    out_p = run_dir / 'tp1-pie-analysis.json'
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'\nSaved -> {out_p}')


if __name__ == '__main__':
    main()

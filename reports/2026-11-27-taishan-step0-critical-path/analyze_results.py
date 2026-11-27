"""Analyze Step 0 critical-path breakdown: decode pie chart, miss buckets, NUMA phases, and prefill stages."""
import json
from pathlib import Path
import statistics
import sys

from prefill_gate import check_parity, parse_kt_phase_lines


def _mean_ms(stat):
    return None if not stat or stat['count'] == 0 else (stat['sum_ns'] / stat['count']) / 1e6


def _mean_us(stat):
    return None if not stat or stat['count'] == 0 else (stat['sum_ns'] / stat['count']) / 1e3


def compute_kt_phase_delta(before_rows, after_rows):
    """Compute per-NUMA-pool average quant/gateup/down us over the interval [before, after]."""
    b_map = {r['tp']: r for r in before_rows}
    a_map = {r['tp']: r for r in after_rows}
    per_tp = {}
    for tp in sorted(a_map):
        a = a_map[tp]
        b = b_map.get(tp)
        if b is not None and a['calls'] > b['calls']:
            dc = a['calls'] - b['calls']
            q = (a['calls'] * a['quant_us'] - b['calls'] * b['quant_us']) / dc
            gu = (a['calls'] * a['gateup_us'] - b['calls'] * b['gateup_us']) / dc
            dn = (a['calls'] * a['down_us'] - b['calls'] * b['down_us']) / dc
        else:
            dc = a['calls']
            q, gu, dn = a['quant_us'], a['gateup_us'], a['down_us']
        per_tp[f'tp{tp}'] = dict(
            delta_calls=dc,
            quant_us=round(q, 2),
            gateup_us=round(gu, 2),
            down_us=round(dn, 2),
            total_us=round(q + gu + dn, 2),
        )
    if not per_tp:
        return None
    totals = [v['total_us'] for v in per_tp.values()]
    return dict(
        per_tp=per_tp,
        mean_tp_total_us=round(statistics.mean(totals), 2),
        max_tp_total_us=round(max(totals), 2),
        min_tp_total_us=round(min(totals), 2),
        straggler_gap_us=round(max(totals) - min(totals), 2),
        per_token_max_tp_ms=round(max(totals) * 43 / 1000.0, 3),
        per_token_quant_ms=round(statistics.mean(v['quant_us'] for v in per_tp.values()) * 43 / 1000.0, 3),
        per_token_gateup_ms=round(statistics.mean(v['gateup_us'] for v in per_tp.values()) * 43 / 1000.0, 3),
        per_token_down_ms=round(statistics.mean(v['down_us'] for v in per_tp.values()) * 43 / 1000.0, 3),
    )


def aggregate_profiles(remote_root, profile_rows):
    """Aggregate formal profile requests for one prompt-length bucket."""
    prefill_keys = (
        'prefetch_wait_ns',
        'h2d_ns',
        'chunk_prep_ns',
        'ascendc_kernel_ns',
        'post_rearrange_transpose_ns',
        'format_cast_nz_copy_ns',
        'gmm_compute_ns',
        'resident_gather_ns',
        'resident_mask_update_ns',
        'layer_total_ns',
    )
    prefill_acc = {k: [] for k in prefill_keys}
    prefill_span_ms = []
    server_prefill_ms = []
    tpot_list = []

    sync_by_m = {str(m): dict(count=0, sum_ns=0) for m in range(7)}
    period_by_m = {str(m): dict(count=0, sum_ns=0) for m in range(7)}
    gap_by_m = {str(m): dict(count=0, sum_ns=0) for m in range(7)}
    inter_token_gap = dict(count=0, sum_ns=0)
    token_period = dict(count=0, sum_ns=0)
    total_callbacks = 0
    total_routes = 0
    total_hits = 0
    total_observer_ns = 0
    total_sync_ns = 0
    phase_deltas = []

    for row in profile_rows:
        prof = json.loads((remote_root / row['profile_file']).read_text(encoding='utf-8'))
        for k in prefill_keys:
            prefill_acc[k].append(prof['prefill']['stages_ns'].get(k, 0) / 1e6)
        prefill_span_ms.append(prof['prefill']['span_ns'] / 1e6)
        server_prefill_ms.append(row['server_prefill_seconds'] * 1000.0)
        tpot_list.append(row['tpot_ms'])

        dec = prof['decode']
        total_callbacks += dec['callbacks']
        total_routes += dec['total_routes']
        total_hits += dec['total_hits']
        total_observer_ns += dec['observer_ns']
        for m in range(7):
            sm = dec['sync_by_misses'][str(m)]
            sync_by_m[str(m)]['count'] += sm['count']
            sync_by_m[str(m)]['sum_ns'] += sm['sum_ns']
            total_sync_ns += sm['sum_ns']

            pm = dec['period_by_misses'][str(m)]
            period_by_m[str(m)]['count'] += pm['count']
            period_by_m[str(m)]['sum_ns'] += pm['sum_ns']

            gm = dec['gap_by_misses'][str(m)]
            gap_by_m[str(m)]['count'] += gm['count']
            gap_by_m[str(m)]['sum_ns'] += gm['sum_ns']

        inter_token_gap['count'] += dec['inter_token_gap']['count']
        inter_token_gap['sum_ns'] += dec['inter_token_gap']['sum_ns']
        token_period['count'] += dec['token_period']['count']
        token_period['sum_ns'] += dec['token_period']['sum_ns']

        if row.get('kt_phase_after'):
            delta = compute_kt_phase_delta(row.get('kt_phase_before', []), row['kt_phase_after'])
            if delta:
                phase_deltas.append(delta)

    med_server_prefill_ms = statistics.median(server_prefill_ms)
    prefill_stages_ms = {k[:-3] + '_ms': round(statistics.median(v), 2) for k, v in prefill_acc.items()}
    prefill_stages_ms['non_moe_prefill_ms'] = round(
        med_server_prefill_ms - prefill_stages_ms['layer_total_ms'], 2
    )
    prefill_stages_pct = {
        k: round(100.0 * val / med_server_prefill_ms, 2) if med_server_prefill_ms > 0 else 0.0
        for k, val in prefill_stages_ms.items()
        if k != 'layer_total_ms'
    }

    miss_buckets = {}
    for m in range(7):
        key = str(m)
        cnt = sync_by_m[key]['count']
        miss_buckets[key] = dict(
            count=cnt,
            share_pct=round(100.0 * cnt / total_callbacks, 2) if total_callbacks else 0.0,
            sync_mean_us=round(_mean_us(sync_by_m[key]), 1) if cnt else None,
            layer_period_mean_us=round(_mean_us(period_by_m[key]), 1) if period_by_m[key]['count'] else None,
            inter_layer_gap_mean_us=round(_mean_us(gap_by_m[key]), 1) if gap_by_m[key]['count'] else None,
        )

    med_tpot = statistics.median(tpot_list)
    mean_sync_per_token_ms = (total_sync_ns / total_callbacks * 43 / 1e6) if total_callbacks else 0.0
    mean_observer_per_token_ms = (total_observer_ns / total_callbacks * 43 / 1e6) if total_callbacks else 0.0
    zero_miss_waste_per_token_ms = (sync_by_m['0']['sum_ns'] / total_callbacks * 43 / 1e6) if total_callbacks else 0.0
    inter_tok_ms = _mean_ms(inter_token_gap)
    tok_period_ms = _mean_ms(token_period)

    return dict(
        formal_requests=len(profile_rows),
        server_prefill_ms=round(med_server_prefill_ms, 2),
        prefill_span_ms=round(statistics.median(prefill_span_ms), 2),
        prefill_stages_ms=prefill_stages_ms,
        prefill_stages_pct=prefill_stages_pct,
        decode=dict(
            client_tpot_ms=round(med_tpot, 3),
            callback_token_period_ms=round(tok_period_ms, 3) if tok_period_ms is not None else None,
            hit_rate=round(total_hits / total_routes, 6) if total_routes else 0.0,
            zero_miss_layer_pct=miss_buckets['0']['share_pct'],
            callback_sync_per_token_ms=round(mean_sync_per_token_ms, 3),
            zero_miss_sync_waste_per_token_ms=round(zero_miss_waste_per_token_ms, 3),
            observer_per_token_ms=round(mean_observer_per_token_ms, 3),
            inter_token_gap_ms=round(inter_tok_ms, 3) if inter_tok_ms is not None else None,
            non_callback_per_token_ms=round(med_tpot - mean_sync_per_token_ms - mean_observer_per_token_ms, 3),
            miss_buckets=miss_buckets,
            kt_phase_cpp=phase_deltas,
        ),
    )


def analyze_run(run_dir):
    run_path = Path(run_dir)
    remote_root = run_path / 'remote' if (run_path / 'remote' / 'requests.jsonl').exists() else run_path
    rows = [json.loads(line) for line in (remote_root / 'requests.jsonl').read_text(encoding='utf-8').splitlines()]
    clean_rows = [r for r in rows if r['phase'] == 'clean']
    profile_rows = [r for r in rows if r['phase'] == 'profile']
    parity = check_parity(clean_rows, profile_rows)

    cases = sorted({r['case'] for r in rows})
    by_case = {}
    for case in cases:
        c_formal = [r for r in clean_rows if r['case'] == case and r['kind'] == 'formal']
        p_formal = [r for r in profile_rows if r['case'] == case and r['kind'] == 'formal']
        clean_med = {
            k: round(statistics.median(r[k] for r in c_formal), 3)
            for k in ('ttft_seconds', 'server_prefill_seconds', 'tpot_ms', 'decode_tokens_per_second', 'total_seconds')
        }
        prof_med = {
            k: round(statistics.median(r[k] for r in p_formal), 3)
            for k in ('ttft_seconds', 'server_prefill_seconds', 'tpot_ms', 'decode_tokens_per_second', 'total_seconds')
        }
        overhead = dict(
            ttft_delta_s=round(prof_med['ttft_seconds'] - clean_med['ttft_seconds'], 3),
            tpot_delta_ms=round(prof_med['tpot_ms'] - clean_med['tpot_ms'], 3),
            total_delta_s=round(prof_med['total_seconds'] - clean_med['total_seconds'], 3),
        )
        by_case[case] = dict(
            clean_median=clean_med,
            profile_median=prof_med,
            instrumentation_overhead=overhead,
            breakdown=aggregate_profiles(remote_root, p_formal),
        )

    result = dict(
        run_dir=str(run_path),
        parity=parity,
        cases=by_case,
        diagnostic_only=True,
    )
    out = run_path / 'step0-analysis.json'
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return result


def main(argv):
    if len(argv) != 2:
        print('Usage: analyze_results.py <run-dir>', file=sys.stderr)
        return 2
    result = analyze_run(argv[1])
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))

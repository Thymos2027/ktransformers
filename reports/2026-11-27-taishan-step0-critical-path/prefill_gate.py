"""Validate Step 0 startup config, KV capacity, streaming audit, profile completeness, and output parity."""
import json
from pathlib import Path
import re
import statistics
import sys

try:
    import prior_gate
except ModuleNotFoundError:
    _prev = Path(__file__).resolve().parent.parent / '2026-11-27-taishan-residency-ablation'
    if _prev.is_dir():
        sys.path.insert(1, str(_prev))
    import prior_gate

PHASES = ('clean', 'profile')
capacity = prior_gate.capacity
validate_request = prior_gate.validate_request
KT_PHASE_RE = re.compile(
    r'\[KT_PHASE tp(\d+)\]\s+n=(\d+)\s+avg/layer-call:\s+'
    r'quant=([\d.]+)us\s+gateup=([\d.]+)us\s+down=([\d.]+)us'
)


def parse_kt_phase_lines(text):
    rows = []
    for tp, n, q, gu, dn in KT_PHASE_RE.findall(text):
        rows.append(
            dict(
                tp=int(tp),
                calls=int(n),
                quant_us=float(q),
                gateup_us=float(gu),
                down_us=float(dn),
            )
        )
    return rows


def latest_kt_phase_by_tp(text):
    latest = {}
    for row in parse_kt_phase_lines(text):
        latest[row['tp']] = row
    return [latest[tp] for tp in sorted(latest)]


def startup(log, phase):
    if phase not in PHASES:
        raise ValueError('Unknown Step 0 phase: ' + str(phase))
    configs = re.findall(r'\[STEP0 CONFIG\] (\{[^\n]+\})', log)
    if len(configs) != 1:
        raise RuntimeError('Missing unique Step 0 configuration')
    config = json.loads(configs[0])
    is_profile = phase == 'profile'
    expected = dict(
        STEP0_PHASE=phase,
        KT_PREFILL_STREAM='1',
        KT_DYNAMIC_RESIDENT='1',
        KT_SIDE_STREAM='1',
        KT_MXFP4_DEPOOL='1',
        KT_MXFP4_GGUF_DEDUP='1',
        KT_STREAM_WARMUP='0',
        KT_DECODE_RESIDENCY='0',
        KT_STEP0_PROFILE='1' if is_profile else '0',
        TASK_QUEUE_ENABLE='1',
        KT_MOE_PHASE_TIMING='1' if is_profile else None,
        KT_MOE_PHASE_TIMING_INTERVAL='430' if is_profile else None,
    )
    if any(config.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f'Resolved Step 0 config mismatch for {phase}: {config}')
    for marker in (
        'tp_size=1',
        'ep_size=1',
        'kt_num_gpu_experts=32',
        'kt_cpuinfer=96',
        'kt_threadpool_count=4',
        'max_running_requests=1',
        'max_total_tokens=16384',
        'chunked_prefill_size=8192',
        'Capture target decode NPU graph end',
    ):
        if marker not in log:
            raise RuntimeError('Missing startup marker: ' + marker)
    if sorted(map(int, re.findall(prior_gate.SIDE_AUDIT, log))) != list(range(43)):
        raise RuntimeError('Incomplete side-stream capture')
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|' + prior_gate.FALLBACK, log):
        raise RuntimeError('Execution failure or silent fallback')
    return dict(passed=True, phase=phase, config=config)


def audit_request(delta, phase, prompt_tokens, profile=None):
    if re.search(prior_gate.FALLBACK, delta):
        raise RuntimeError('Streaming/residency fallback detected')
    layers = [(int(a), int(b)) for a, b in re.findall(prior_gate.AUDIT, delta)]
    if layers != [(i, prompt_tokens) for i in range(43)] or 'inline resident:' not in delta:
        raise RuntimeError('Incomplete per-request streaming/prefill reset')
    if phase == 'clean':
        if parse_kt_phase_lines(delta):
            raise RuntimeError('Unexpected KT_PHASE output in clean phase')
        return dict(passed=True, phase=phase, streamed_layers=43)

    if profile is None:
        raise RuntimeError('Missing profile payload for profile phase')
    if profile['prompt_tokens'] != prompt_tokens:
        raise RuntimeError('Profile prompt_tokens mismatch')
    if profile['prefill']['layers_profiled'] != 43:
        raise RuntimeError('Profile prefill did not cover all 43 layers')
    dec = profile['decode']
    if dec['callbacks'] < 999 * 43:
        raise RuntimeError(f'Incomplete decode callbacks: {dec["callbacks"]}')
    if dec['total_routes'] != dec['callbacks'] * 6:
        raise RuntimeError('Route count does not match 6 * callbacks')
    if sum(v['count'] for v in dec['sync_by_misses'].values()) != dec['callbacks']:
        raise RuntimeError('sync_by_misses bucket sum mismatch')
    if profile.get('resident_counts') != [32] * 43:
        raise RuntimeError('Resident mask counts changed from K32')
    phase_lines = parse_kt_phase_lines(delta)
    seen_tps = sorted({r['tp'] for r in phase_lines})
    if seen_tps != [0, 1, 2, 3]:
        raise RuntimeError(f'Missing KT_PHASE lines for all 4 NUMA pools: {seen_tps}')
    return dict(
        passed=True,
        phase=phase,
        streamed_layers=43,
        callbacks=dec['callbacks'],
        hit_rate=dec['hit_rate'],
        kt_phase_lines=len(phase_lines),
    )


def check_parity(clean_rows, profile_rows):
    by_key = {(r['case'], r['iteration']): r['output_ids'] for r in clean_rows}
    checked = 0
    for row in profile_rows:
        key = (row['case'], row['iteration'])
        if key not in by_key:
            raise RuntimeError(f'Missing clean reference for {key}')
        if row['output_ids'] != by_key[key]:
            raise RuntimeError(f'Output ID mismatch between clean and profile for {key}')
        checked += 1
    return dict(passed=True, checked_requests=checked)


def summarize(rows, cases):
    expected = {(p, c['name'], i) for p in PHASES for c in cases for i in range(3)}
    if len(rows) != len(expected) or {(r['phase'], r['case'], r['iteration']) for r in rows} != expected:
        raise RuntimeError('Incomplete two-phase Step 0 request matrix')
    clean_rows = [r for r in rows if r['phase'] == 'clean']
    profile_rows = [r for r in rows if r['phase'] == 'profile']
    parity = check_parity(clean_rows, profile_rows)
    groups = []
    for p in PHASES:
        for c in cases:
            chosen = [r for r in rows if r['phase'] == p and r['case'] == c['name'] and r['kind'] == 'formal']
            groups.append(
                dict(
                    phase=p,
                    case=c['name'],
                    formal_requests=len(chosen),
                    metrics={
                        k: statistics.median(r[k] for r in chosen)
                        for k in ('ttft_seconds', 'server_prefill_seconds', 'tpot_ms', 'decode_tokens_per_second', 'total_seconds')
                    },
                )
            )
    return dict(
        groups=groups,
        parity=parity,
        formal_requests=8,
        warmup_requests=4,
        phases=list(PHASES),
        diagnostic_only=True,
        results_require_review=True,
    )

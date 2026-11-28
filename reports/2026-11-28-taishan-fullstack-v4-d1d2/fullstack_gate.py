"""Validate Full-Stack Merge (Prefill v4 + Decode D1+D2) ABBA phases, audits, and bit-exact parity."""
import json
import math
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

PHASES = ('base0', 'opt0', 'opt1', 'base1')
FAST_CB_AUDIT = r'\[KT FAST CB AUDIT\] layer=(\d+) direct_cpp=True'
capacity = prior_gate.capacity


def startup(log, phase):
    if phase not in PHASES:
        raise ValueError('Unknown phase: ' + str(phase))
    configs = re.findall(r'\[FULLSTACK CONFIG\] (\{[^\n]+\})', log)
    if len(configs) != 1:
        raise RuntimeError('Missing unique FULLSTACK config')
    config = json.loads(configs[0])
    is_opt = phase.startswith('opt')
    expected = dict(
        FULLSTACK_PHASE=phase,
        KT_PREFILL_STREAM='1',
        KT_DYNAMIC_RESIDENT='1',
        KT_SIDE_STREAM='1',
        KT_MXFP4_DEPOOL='1',
        KT_MXFP4_GGUF_DEDUP='1',
        KT_STREAM_WARMUP='0',
        KT_DECODE_RESIDENCY='0',
        KT_PREFILL_OPT='1' if is_opt else '0',
        KT_DECODE_FAST_CB='1' if is_opt else '0',
        TASK_QUEUE_ENABLE='1',
    )
    if any(config.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f'Resolved config mismatch for {phase}: {config}')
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
    fast_layers = sorted(map(int, re.findall(FAST_CB_AUDIT, log)))
    if is_opt and fast_layers != list(range(43)):
        raise RuntimeError(f'Incomplete direct C++ callback capture in {phase}: {len(fast_layers)} layers')
    if (not is_opt) and fast_layers:
        raise RuntimeError(f'Direct C++ callback unexpectedly active in {phase}: {fast_layers}')
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|' + prior_gate.FALLBACK, log):
        raise RuntimeError('Execution failure or silent fallback')
    return dict(
        passed=True,
        phase=phase,
        arm='opt' if is_opt else 'base',
        fast_cb_layers=len(fast_layers),
        prefill_opt_logged='[KT_PREFILL_OPT]' in log,
        config=config,
    )


def validate_request(row, prompt_tokens, output_tokens):
    events = row['token_events']
    if (
        row['usage'] != dict(prompt_tokens=prompt_tokens, completion_tokens=output_tokens)
        or len(row['output_ids']) != output_tokens
        or any(type(t) is not int for t in row['output_ids'])
        or not row['done']
        or row['finish_reason'] != 'length'
        or row['content_anomaly']
    ):
        raise RuntimeError('Incomplete or anomalous fixed-length model output')
    counts = [e['completion_tokens'] for e in events]
    times = [e['seconds'] for e in events]
    if len(events) < 2 or counts[0] != 1 or counts[-1] != output_tokens:
        raise RuntimeError('Incomplete token arrival stream')
    if any(b <= a for a, b in zip(counts, counts[1:])) or any(b <= a for a, b in zip(times, times[1:])):
        raise RuntimeError('Non-increasing stream counts or timestamps')
    actual_tpot = 1000.0 * (times[-1] - times[0]) / (output_tokens - 1)
    if not math.isclose(actual_tpot, row['tpot_ms'], rel_tol=1e-12):
        raise RuntimeError('TPOT differs from raw events')
    return dict(passed=True, notification_count=len(events), output_tokens=output_tokens)


def audit_request(delta, phase, prompt_tokens):
    if re.search(prior_gate.FALLBACK, delta):
        raise RuntimeError('Streaming/residency fallback detected')
    layers = [(int(a), int(b)) for a, b in re.findall(prior_gate.AUDIT, delta)]
    if layers != [(i, prompt_tokens) for i in range(43)] or 'inline resident:' not in delta:
        raise RuntimeError('Incomplete 43-layer streaming prefill or inline resident update')
    return dict(passed=True, phase=phase, streamed_layers=43)


def check_parity(rows):
    refs = {}
    checked = 0
    for r in rows:
        key = (r['case'], r['output_tokens'])
        if r['phase'] == 'base0' and key not in refs:
            refs[key] = r['output_ids']
    for r in rows:
        key = (r['case'], r['output_tokens'])
        if key not in refs:
            raise RuntimeError(f'Missing base0 reference for {key}')
        if r['output_ids'] != refs[key]:
            first_diff = next((i for i, (a, b) in enumerate(zip(r['output_ids'], refs[key])) if a != b), -1)
            raise RuntimeError(
                f'Output ID mismatch in {r["phase"]} {key} iter={r["iteration"]} at token {first_diff}'
            )
        checked += 1
    return dict(passed=True, checked_requests=checked, unique_case_refs=len(refs))


def summarize(rows):
    parity = check_parity(rows)
    groups = []
    keys = sorted({(r['case'], r['output_tokens']) for r in rows})
    for case, out_tok in keys:
        for phase in PHASES:
            chosen = [
                r for r in rows
                if r['phase'] == phase and r['case'] == case and r['output_tokens'] == out_tok and r['kind'] == 'formal'
            ]
            if not chosen:
                continue
            groups.append(
                dict(
                    phase=phase,
                    arm='opt' if phase.startswith('opt') else 'base',
                    case=case,
                    output_tokens=out_tok,
                    formal_requests=len(chosen),
                    metrics={
                        k: round(statistics.median(r[k] for r in chosen), 4)
                        for k in ('ttft_seconds', 'server_prefill_seconds', 'server_prefill_tokens_per_second',
                                  'tpot_ms', 'decode_tokens_per_second', 'total_seconds')
                    },
                )
            )
    return dict(
        groups=groups,
        parity=parity,
        phases=list(PHASES),
        formal_requests=sum(1 for r in rows if r['kind'] == 'formal'),
        warmup_requests=sum(1 for r in rows if r['kind'] == 'warmup'),
        results_require_review=True,
    )

"""Check execution paths, source identity and request-level ablation invariants."""
import json
import re
import statistics
import prior_gate

PHASES = ('a0', 'o0', 'f0', 'u0', 'u1', 'f1', 'o1', 'a1')
MODES = dict(a='off', o='observe', f='fixed', u='online')
capacity = prior_gate.capacity
validate_request = prior_gate.validate_request


def events(log):
    return [json.loads(s) for s in re.findall(r'\[KT ABLATION\] (\{[^\n]+\})', log)]


def startup(log, phase):
    configs = re.findall(r'\[RESIDENCY CONFIG\] (\{[^\n]+\})', log)
    if len(configs) != 1:
        raise RuntimeError('Missing unique ablation configuration')
    config = json.loads(configs[0])
    expected = dict(KT_ABLATION_MODE=MODES[phase[0]], KT_DECODE_RESIDENCY='0',
        KT_PREFILL_STREAM='1', KT_DYNAMIC_RESIDENT='1', KT_SIDE_STREAM='1',
        KT_MXFP4_DEPOOL='1', KT_MXFP4_GGUF_DEDUP='1', KT_STREAM_WARMUP='0',
        KT_RESIDENCY_CACHE_MIB='65536', KT_RESIDENCY_INTERVAL='32',
        KT_RESIDENCY_BUDGET='8', TASK_QUEUE_ENABLE='1')
    if any(config.get(k) != v for k, v in expected.items()):
        raise RuntimeError('Resolved ablation environment differs')
    for marker in ('tp_size=1', 'ep_size=1', 'kt_num_gpu_experts=32', 'kt_cpuinfer=96',
                   'kt_threadpool_count=4', 'max_running_requests=1', 'max_total_tokens=16384',
                   'chunked_prefill_size=8192', 'Capture target decode NPU graph end'):
        if marker not in log:
            raise RuntimeError('Missing startup marker: '+marker)
    if sorted(map(int, re.findall(prior_gate.SIDE_AUDIT, log))) != list(range(43)):
        raise RuntimeError('Incomplete side-stream capture')
    ready = [e for e in events(log) if e['event'] == 'prepared_ready']
    if len(ready) != 1 or not 0 < ready[0]['cache_bytes'] <= 64*1024**3:
        raise RuntimeError('Missing bounded common prepared cache')
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|'+prior_gate.FALLBACK, log):
        raise RuntimeError('Execution failure or silent fallback')
    return dict(passed=True, mode=MODES[phase[0]], config=config, prepared=ready[0])


def audit_request(delta, phase, prompt_tokens, audit, kind):
    if re.search(prior_gate.FALLBACK, delta):
        raise RuntimeError('Streaming/residency fallback')
    layers = [(int(a), int(b)) for a,b in re.findall(prior_gate.AUDIT, delta)]
    if layers != [(i, prompt_tokens) for i in range(43)] or 'inline resident:' not in delta:
        raise RuntimeError('Incomplete per-request streaming/prefill reset')
    mode = MODES[phase[0]]
    if (audit['mode'] != mode or audit['prompt_tokens'] != prompt_tokens or
            audit['control']['kind'] != kind or audit['cache_bytes'] > 64*1024**3):
        raise RuntimeError('Request audit identity mismatch')
    observed = mode in ('observe', 'online') or kind == 'diagnostic'
    if audit['observed'] != observed:
        raise RuntimeError('Incorrect route observation arm')
    if observed and (audit['route_999'] is None or audit['route_999']['choices'] != 999*43*6):
        raise RuntimeError('Missing full-decode route accounting')
    updates = [e for e in events(delta) if e['event'] == 'update']
    if mode == 'online':
        if len(updates) != 31 or audit['epochs'] != 31:
            raise RuntimeError('Incomplete online update boundaries')
        for i, row in enumerate(updates, 1):
            if (row['completed_decodes'] != 32*i or not 0 <= row['promotions'] <= 8 or
                    row['route_choices'] != row['completed_decodes']*43*6):
                raise RuntimeError('Update budget/observation mismatch')
    elif updates or audit['promotions'] or audit['transfer_bytes']:
        raise RuntimeError('Arm without online copies performed promotion')
    if kind != 'warmup' and audit['cache_misses']:
        raise RuntimeError('Cold preparation leaked into formal/diagnostic timing')
    if mode == 'fixed' and not any(e['event'] == 'fixed_applied' for e in events(delta)):
        raise RuntimeError('Calibrated fixed placement was not applied')
    return dict(passed=True, mode=mode, updates=updates, audit=audit)


def summarize(rows, cases):
    expected = {(p,c['name'],i) for p in PHASES for c in cases for i in range(4)}
    if len(rows) != len(expected) or {(r['phase'],r['case'],r['iteration']) for r in rows} != expected:
        raise RuntimeError('Incomplete eight-load matrix')
    groups = []
    for p in PHASES:
        for c in cases:
            chosen = [r for r in rows if r['phase']==p and r['case']==c['name'] and r['kind']=='formal']
            for row in chosen:
                validate_request(row,c['prompt_tokens'])
                if not row['ablation_audit']['passed']:
                    raise RuntimeError('Unverified execution path')
            groups.append(dict(phase=p, mode=MODES[p[0]], case=c['name'],
                metrics={k:statistics.median(r[k] for r in chosen) for k in (
                    'ttft_seconds','tpot_ms','decode_tokens_per_second','total_seconds')},
                evaluation_257_1000_tpot_ms=statistics.median([
                    r['evaluation_257_1000_tpot_ms'] for r in chosen
                    if r['evaluation_257_1000_tpot_ms'] is not None]) if any(
                        r['evaluation_257_1000_tpot_ms'] is not None for r in chosen) else None))
    return dict(groups=groups, formal_requests=48, warmup_requests=16,
        independent_loads_per_arm=2, order=list(PHASES), results_require_review=True,
        correctness_accepted=False, diagnostic_requests_excluded=True,
        interpretation='Same-prompt trajectory-calibrated placement diagnostic; not a general serving benchmark')

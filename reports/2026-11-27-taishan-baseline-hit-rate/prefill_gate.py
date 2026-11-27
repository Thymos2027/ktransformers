"""Validate baseline execution; route coverage is the diagnostic outcome."""
import json
import re
import prior_gate

PHASES = ('baseline',)
capacity = prior_gate.capacity
validate_request = prior_gate.validate_request


def startup(log, phase):
    configs = re.findall(r'\[RESIDENCY CONFIG\] (\{[^\n]+\})', log)
    if len(configs) != 1:
        raise RuntimeError('Missing resolved baseline environment')
    config = json.loads(configs[0])
    expected = dict(KT_PREFILL_STREAM='1', KT_DYNAMIC_RESIDENT='1', KT_SIDE_STREAM='1',
                    KT_MXFP4_DEPOOL='1', KT_MXFP4_GGUF_DEDUP='1', KT_STREAM_WARMUP='0',
                    KT_DECODE_RESIDENCY='0', KT_BASELINE_ROUTE_AUDIT='1', TASK_QUEUE_ENABLE='1')
    if any(config.get(k) != v for k, v in expected.items()):
        raise RuntimeError('Resolved baseline configuration changed')
    for marker in ('tp_size=1', 'ep_size=1', 'kt_num_gpu_experts=32', 'kt_cpuinfer=96',
                   'kt_threadpool_count=4', 'max_running_requests=1', 'max_total_tokens=16384',
                   'chunked_prefill_size=8192', 'Capture target decode NPU graph end'):
        if marker not in log:
            raise RuntimeError('Missing startup marker: '+marker)
    if sorted(map(int, re.findall(prior_gate.SIDE_AUDIT, log))) != list(range(43)):
        raise RuntimeError('Side stream capture incomplete')
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|'+prior_gate.FALLBACK, log):
        raise RuntimeError('Runtime error or fallback')
    return dict(passed=True, config=config, diagnostic_only=True)


def request_audit(delta, prompt_tokens):
    if re.search(prior_gate.FALLBACK, delta) or '[KT RESIDENCY]' in delta:
        raise RuntimeError('Fallback or unexpected decode residency activity')
    layers = [(int(a), int(b)) for a, b in re.findall(prior_gate.AUDIT, delta)]
    if layers != [(i, prompt_tokens) for i in range(43)] or 'inline resident:' not in delta:
        raise RuntimeError('Incomplete prefill resident reset')
    return dict(passed=True, streamed_layers=43, decode_promotions=0)

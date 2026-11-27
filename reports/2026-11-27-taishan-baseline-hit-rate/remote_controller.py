"""Detached NPU2 diagnostic of the full fixed-resident decode history."""
import gzip
import hashlib
import json
import threading
import time
import traceback

import runtime_support as support
import prefill_gate
import workload
from route_analysis import analyze

core = support.core
core.NAMES = {phase: f'dsv4-tp2-{core.RUN_ID}-{phase}' for phase in ('environment', 'baseline')}
core.DEADLINE = time.monotonic() + 3600
FROZEN_SHA = '83584956389bd4d179c2ac78d8f6ff36fba3fb0adc736673c483e19d269de52f'


def read_log(phase):
    core.capture_logs(phase)
    return (core.LOGS/f'{phase}.log').read_text(errors='replace')


def probe():
    core.status('environment_probe')
    core.create_container('environment')
    try:
        exit_code = core.docker('wait', core.NAMES['environment'], timeout=600)
        log = read_log('environment')
        records = [json.loads(line.split('KT environment: ', 1)[1])
                   for line in log.splitlines() if line.startswith('KT environment: ')]
        if (exit_code != '0' or len(records) != 1 or
                records[0]['extension_sha256'] != '9b21e209ff3cfd63fe1068b18516b686962f69b7f4f8342a4bcef366931ef8c8' or
                not json.loads((core.ROOT/'kernel-probe.json').read_text())['passed']):
            raise RuntimeError('Pinned environment/AscendC probe failed')
    finally:
        core.docker('stop', '-t', '3', core.NAMES['environment'], check=False)
        read_log('environment')


def measure(cases, flush_ids):
    reference = json.loads((core.ROOT/'reference-output-ids.json').read_text())
    serial = 0
    for case in cases:
        for iteration in range(4):
            serial += 1
            core.safe()
            core.status('collecting_routes', case=case['name'], iteration=iteration,
                        trace_serial=serial, output_tokens=1000)
            support.snapshot('baseline', f'{case["name"]}-{iteration}-before')
            before = read_log('baseline')
            result = workload.generate(core, case['token_ids'], 1000)
            result.update(phase='baseline', case=case['name'], iteration=iteration,
                          kind='warmup' if iteration == 0 else 'formal', diagnostic_only=True)
            try:
                result.update(prefill_gate.validate_request(result, case['prompt_tokens']))
                result['streaming_audit'] = prefill_gate.request_audit(
                    read_log('baseline')[len(before):], case['prompt_tokens'])
                # A short prefill drains all callbacks and flushes the preceding trace.
                # Every measured long prefill resets its own hot set afterwards.
                flush = workload.generate(core, flush_ids, 1)
                workload.append(core, 'flush-requests.jsonl', dict(trace_serial=serial, **flush))
                ready = json.loads((core.ROOT/'route-ready.json').read_text())
                if ready['request'] != serial:
                    raise RuntimeError('Missing or stale completed request trace')
                trace_path = core.ROOT/'routes'/f'request-{serial:04d}.json.gz'
                with gzip.open(trace_path, 'rt', encoding='utf-8') as stream:
                    trace = json.load(stream)
                if (trace['prompt_tokens'] != case['prompt_tokens'] or
                        not trace['fixed_resident_set_verified']):
                    raise RuntimeError('Trace identity or fixed resident set changed')
                result['route_audit'] = analyze(trace, result['output_ids'])
                result['route_trace'] = str(trace_path.relative_to(core.ROOT))
                result['matches_previous_baseline_output_ids'] = result['output_ids'] == reference[case['name']]
                result['route_trace_sha256'] = hashlib.sha256(trace_path.read_bytes()).hexdigest()
            except Exception as exc:
                result['diagnostic_error'] = str(exc)
                workload.append(core, 'requests.jsonl', result)
                raise
            workload.append(core, 'requests.jsonl', result)
            support.snapshot('baseline', f'{case["name"]}-{iteration}-after')
    rows = [json.loads(line) for line in (core.ROOT/'requests.jsonl').read_text().splitlines()]
    if len(rows) != 8:
        raise RuntimeError('Incomplete diagnostic request matrix')
    groups = []
    for case in cases:
        selected = [r for r in rows if r['case'] == case['name'] and r['kind'] == 'formal']
        hits = sum(r['route_audit']['full_decode']['hits'] for r in selected)
        choices = sum(r['route_audit']['full_decode']['choices'] for r in selected)
        groups.append(dict(case=case['name'], formal_requests=len(selected), hits=hits, choices=choices,
                           hit_rate=hits/choices, individual_hit_rates=[r['route_audit']['full_decode']['hit_rate'] for r in selected],
                           all_outputs_match_previous_baseline=all(r['matches_previous_baseline_output_ids'] for r in selected)))
    core.atomic(core.ROOT/'summary.json', dict(groups=groups, formal_requests=6, warmup_requests=2,
        diagnostic_only=True, performance_accepted=False, results_require_review=True,
        interpretation='Fresh baseline route measurement; output histories checked against the earlier baseline'))


def main():
    core.LOGS.mkdir(exist_ok=True)
    guard, error, started, clean = None, None, False, False
    core.status('preflight')
    try:
        support.preflight()
        started = True
        guard = threading.Thread(target=core.watchdog, daemon=True)
        guard.start()
        frozen = core.ROOT/'frozen-workloads.json'
        if hashlib.sha256(frozen.read_bytes()).hexdigest() != FROZEN_SHA:
            raise RuntimeError('Frozen workload identity changed')
        value = json.loads(frozen.read_text())
        cases = [next(c for c in value['prefill'] if c['prompt_tokens'] == n) for n in (1024, 4096)]
        core.prepare()
        core.atomic(core.ROOT/'bundle-sha256.json', {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in core.ROOT.iterdir() if p.suffix in ('.py', '.sh', '.md', '.json')})
        core.atomic(core.ROOT/'benchmark-config.json', dict(image=core.IMAGE, sglang_commit=core.COMMIT,
            tp=1, ep=1, dp=1, physical_npu=2, experts=32, cpu_threads=96, threadpools=4,
            prefill_stream=1, prefill_dynamic_resident=1, side_stream=1, decode_residency=0,
            graph='decode_only', context=8192, chunk=8192, full_tokens=16384, swa_tokens=8192,
            output_tokens=1000, formal_requests=6, warmup_requests=2, original_final_state='stopped',
            diagnostic_only=True, per_step_input_scalar_read=True, npu5_workloads_retained=True))
        probe()
        core.status('loading', phase_id='baseline')
        core.create_container('baseline')
        core.wait_health(workload.BASE, core.NAMES['baseline'], 2400)
        log = read_log('baseline')
        core.atomic(core.ROOT/'baseline-startup-audit.json', prefill_gate.startup(log, 'baseline'))
        info = core.request(workload.BASE, '/server_info')
        core.atomic(core.ROOT/'baseline-server-info.json', info)
        core.atomic(core.ROOT/'baseline-capacity-audit.json', prefill_gate.capacity(log, info))
        for case in cases:
            if workload.tokenize(core, case['messages'])['tokens'] != case['token_ids']:
                raise RuntimeError('Tokenization changed from the frozen workload')
        measure(cases, value['short'][0]['token_ids'])
        prefill_gate.startup(read_log('baseline'), 'baseline')
        core.status('measurements_complete', measurement_summary_saved=True,
                    diagnostic_only=True, results_require_review=True)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        core.atomic(core.ROOT/'failure.json', dict(at=core.now(), error=error, traceback=traceback.format_exc()))
        print(error, flush=True)
    finally:
        if started:
            try:
                clean = support.cleanup()
                if not clean:
                    error = (error+'; ' if error else '')+'cleanup verification failed'
            except Exception as exc:
                error = (error+'; ' if error else '')+f'cleanup error: {exc}'
        core.DONE.set()
        if guard:
            guard.join(timeout=25)
        alarm = core.ALARM.is_set() or (core.ROOT/'abort.json').exists()
        candidate_path = core.ROOT/'candidate.json'
        candidate = json.loads(candidate_path.read_text()) if candidate_path.exists() else {}
        core.atomic(core.ROOT/'deployed-source-sha256.json', {name: hashlib.sha256((core.ROOT/'sglang'/name).read_bytes()).hexdigest()
                    for name in candidate.get('after', {})})
        files = {}
        for path in core.ROOT.rglob('*'):
            relative = path.relative_to(core.ROOT)
            if (not path.is_file() or relative.parts[0] in ('sglang', '__pycache__', 'mxfp4-kernel', 'kernel_meta') or
                    path.suffix in ('.tmp', '.tar', '.so', '.pyc') or path.name in
                    ('heartbeat', 'status.json', 'thermal.jsonl', 'commands.jsonl', 'artifact-manifest.json') or
                    path.name.startswith('controller.')):
                continue
            files[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
        core.atomic(core.ROOT/'artifact-manifest.json', files)
        phase = 'aborted_thermal_or_telemetry' if alarm else ('failed' if error else 'complete')
        core.status(phase, error=error, cleanup_verified=clean, results_require_review=True,
                    original_final_state='stopped', diagnostic_only=True,
                    measurement_summary_saved=(core.ROOT/'summary.json').exists())
    return int(bool(error or alarm))


if __name__ == '__main__':
    raise SystemExit(main())

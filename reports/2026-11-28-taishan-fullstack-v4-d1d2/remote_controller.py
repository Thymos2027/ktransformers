"""Detached ABBA controller for Full-Stack Merge (Prefill v4 + Decode D1+D2)."""
import hashlib
import json
import threading
import time
import traceback

import runtime_support as support
import fullstack_gate
import workload
from cleanup_policy import await_cleanup

core = support.core
core.NAMES = {phase: f'dsv4-tp2-{core.RUN_ID}-{phase}' for phase in ('environment', *fullstack_gate.PHASES)}
core.DEADLINE = time.monotonic() + 2.5 * 3600
FROZEN_SHA = '83584956389bd4d179c2ac78d8f6ff36fba3fb0adc736673c483e19d269de52f'
EXT_SHA = '9b21e209ff3cfd63fe1068b18516b686962f69b7f4f8342a4bcef366931ef8c8'


def read_log(phase):
    core.capture_logs(phase)
    return (core.LOGS / f'{phase}.log').read_text(errors='replace')


def snapshot(phase, stage):
    support.snapshot(phase, stage)
    path = core.ROOT / f'{phase}-{stage}-resources.json'
    value = json.loads(path.read_text())
    listing = core.docker('top', core.NAMES[phase], '-eo', 'pid,args', check=False)
    pids = [line.split()[0] for line in listing.splitlines() if 'sglang::scheduler' in line]
    value['scheduler_numa'] = {pid: core.run(['sudo', '-n', 'numastat', '-p', pid], check=False) for pid in pids}
    core.atomic(path, value)


def stop_phase(phase):
    name = core.NAMES[phase]
    core.docker('stop', '-t', '30', name, timeout=65, check=False)

    def inspect():
        raw_state = core.docker('inspect', '-f', '{{json .State}}', name, check=False)
        states = {name: json.loads(raw_state) if raw_state else None}
        raw_npu = core.run(['npu-smi', 'info'])
        return dict(
            states=states,
            inspection_errors=[],
            npu_smi=raw_npu,
            npu_idle='No running processes found in NPU 2' in raw_npu,
            original_running=core.docker('inspect', '-f', '{{.State.Running}}', core.ORIGINAL),
            port_open=support.port_open(),
        )

    result = await_cleanup(inspect)
    core.capture_logs(phase)
    if not result['passed']:
        raise RuntimeError(f'Phase {phase} did not stop cleanly before next phase')


def probe():
    core.status('environment_probe')
    core.create_container('environment')
    try:
        exit_code = core.docker('wait', core.NAMES['environment'], timeout=900)
        log = read_log('environment')
        records = [
            json.loads(line.split('KT environment: ', 1)[1])
            for line in log.splitlines()
            if line.startswith('KT environment: ')
        ]
        kprobe = json.loads((core.ROOT / 'kernel-probe.json').read_text())
        hgate = json.loads((core.ROOT / 'fullstack-hardware-gate.json').read_text())
        if (
            exit_code != '0'
            or len(records) != 1
            or records[0]['extension_sha256'] != EXT_SHA
            or not kprobe.get('passed')
            or not hgate.get('passed')
        ):
            raise RuntimeError('Pinned environment / Full-Stack hardware gate failed')
    finally:
        core.docker('stop', '-t', '3', core.NAMES['environment'], check=False)
        read_log('environment')


def run_phase(phase, short_cases, long_cases):
    core.status('loading', phase_id=phase)
    core.create_container(phase)
    try:
        core.wait_health(workload.BASE, core.NAMES[phase], 2400)
        log = read_log(phase)
        core.atomic(core.ROOT / f'{phase}-startup-audit.json', fullstack_gate.startup(log, phase))
        info = core.request(workload.BASE, '/server_info')
        core.atomic(core.ROOT / f'{phase}-server-info.json', info)
        core.atomic(core.ROOT / f'{phase}-capacity-audit.json', fullstack_gate.capacity(log, info))
        for case in short_cases:
            if workload.tokenize(core, case['messages'])['tokens'] != case['token_ids']:
                raise RuntimeError('Tokenization changed from frozen workload')
        workload.functional(core, phase, False)

        # 1) Short decode checks: 1024, 4096, 7168 prompts x (1 warmup + 1 formal) x 64 output tokens
        for case in short_cases:
            for iteration in range(2):
                kind = 'warmup' if iteration == 0 else 'formal'
                core.safe()
                core.status('measuring', phase_id=phase, case=case['name'], iteration=iteration, kind=kind, output_tokens=64)
                if iteration == 1:
                    snapshot(phase, f'{case["name"]}-out64-{kind}-{iteration}-before')
                before = read_log(phase)
                result = workload.generate(core, case['token_ids'], 64)
                result.update(phase=phase, arm='opt' if phase.startswith('opt') else 'base',
                              case=case['name'], iteration=iteration, kind=kind, output_tokens=64)
                try:
                    result['timing_audit'] = fullstack_gate.validate_request(result, case['prompt_tokens'], 64)
                    result['streaming_audit'] = fullstack_gate.audit_request(read_log(phase)[len(before):], phase, case['prompt_tokens'])
                except Exception as exc:
                    result['audit_error'] = str(exc)
                    workload.append(core, 'requests.jsonl', result)
                    raise
                workload.append(core, 'requests.jsonl', result)
                if iteration == 1:
                    snapshot(phase, f'{case["name"]}-out64-{kind}-{iteration}-after')

        # 2) Long steady-state decode (1000 tokens) on 1024 and 4096 prompts
        for case in long_cases:
            core.safe()
            core.status('measuring', phase_id=phase, case=case['name'], iteration=0, kind='formal', output_tokens=1000)
            snapshot(phase, f'{case["name"]}-out1000-formal-before')
            before = read_log(phase)
            result = workload.generate(core, case['token_ids'], 1000)
            result.update(phase=phase, arm='opt' if phase.startswith('opt') else 'base',
                          case=case['name'], iteration=0, kind='formal', output_tokens=1000)
            try:
                result['timing_audit'] = fullstack_gate.validate_request(result, case['prompt_tokens'], 1000)
                result['streaming_audit'] = fullstack_gate.audit_request(read_log(phase)[len(before):], phase, case['prompt_tokens'])
            except Exception as exc:
                result['audit_error'] = str(exc)
                workload.append(core, 'requests.jsonl', result)
                raise
            workload.append(core, 'requests.jsonl', result)
            snapshot(phase, f'{case["name"]}-out1000-formal-after')

        fullstack_gate.startup(read_log(phase), phase)
    finally:
        stop_phase(phase)


def main():
    core.LOGS.mkdir(exist_ok=True)
    guard, error, started, clean = None, None, False, False
    core.status('preflight')
    try:
        support.preflight()
        started = True
        guard = threading.Thread(target=core.watchdog, daemon=True)
        guard.start()
        frozen = core.ROOT / 'frozen-workloads.json'
        if hashlib.sha256(frozen.read_bytes()).hexdigest() != FROZEN_SHA:
            raise RuntimeError('Frozen workload identity changed')
        value = json.loads(frozen.read_text())
        short_cases = [next(c for c in value['prefill'] if c['prompt_tokens'] == n) for n in (1024, 4096, 7168)]
        long_cases = [next(c for c in value['prefill'] if c['prompt_tokens'] == n) for n in (1024, 4096)]
        core.prepare()
        core.atomic(
            core.ROOT / 'bundle-sha256.json',
            {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in core.ROOT.iterdir()
             if p.suffix in ('.py', '.sh', '.md', '.json', '.cpp', '.h', '.hpp', '.inc')},
        )
        core.atomic(
            core.ROOT / 'benchmark-config.json',
            dict(
                image=core.IMAGE,
                sglang_commit=core.COMMIT,
                tp=1, ep=1, dp=1,
                physical_npu=2,
                experts=32,
                cpu_threads=96,
                threadpools=4,
                prefill_stream=1,
                prefill_dynamic_resident=1,
                side_stream=1,
                decode_residency=0,
                graph='decode_only',
                context=8192, chunk=8192,
                full_tokens=16384, swa_tokens=8192,
                phases=list(fullstack_gate.PHASES),
                short_prompt_lengths=[1024, 4096, 7168],
                long_prompt_lengths=[1024, 4096],
                formal_requests=20,
                warmup_requests=12,
                original_final_state='stopped',
                npu5_workloads_retained=True,
            ),
        )
        probe()
        for phase in fullstack_gate.PHASES:
            run_phase(phase, short_cases, long_cases)
        rows = [json.loads(line) for line in (core.ROOT / 'requests.jsonl').read_text().splitlines()]
        summary = fullstack_gate.summarize(rows)
        core.atomic(core.ROOT / 'summary.json', summary)
        core.status('measurements_complete', measurement_summary_saved=True, results_require_review=True)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        core.atomic(core.ROOT / 'failure.json', dict(at=core.now(), error=error, traceback=traceback.format_exc()))
        print(error, flush=True)
    finally:
        if started:
            try:
                clean = support.cleanup()
                if not clean:
                    error = (error + '; ' if error else '') + 'cleanup verification failed'
            except Exception as exc:
                error = (error + '; ' if error else '') + f'cleanup error: {exc}'
        core.DONE.set()
        if guard:
            guard.join(timeout=25)
        alarm = core.ALARM.is_set() or (core.ROOT / 'abort.json').exists()
        candidate_path = core.ROOT / 'candidate.json'
        candidate = json.loads(candidate_path.read_text()) if candidate_path.exists() else {}
        core.atomic(
            core.ROOT / 'deployed-source-sha256.json',
            {name: hashlib.sha256((core.ROOT / 'sglang' / name).read_bytes()).hexdigest() for name in candidate.get('after', {})},
        )
        files = {}
        for path in core.ROOT.rglob('*'):
            relative = path.relative_to(core.ROOT)
            if (
                not path.is_file()
                or relative.parts[0] in ('sglang', '__pycache__', 'mxfp4-kernel', 'kernel_meta',
                                         'kt-kernel-opt', 'pypkg_opt', 'third_party')
                or path.suffix in ('.tmp', '.tar', '.so', '.pyc')
                or path.name in ('heartbeat', 'status.json', 'thermal.jsonl', 'commands.jsonl', 'artifact-manifest.json')
                or path.name.startswith('controller.')
            ):
                continue
            files[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
        core.atomic(core.ROOT / 'artifact-manifest.json', files)
        phase_state = 'aborted_thermal_or_telemetry' if alarm else ('failed' if error else 'complete')
        core.status(
            phase_state,
            error=error,
            cleanup_verified=clean,
            results_require_review=True,
            original_final_state='stopped',
            measurement_summary_saved=(core.ROOT / 'summary.json').exists(),
        )
    return int(bool(error or alarm))


if __name__ == '__main__':
    raise SystemExit(main())

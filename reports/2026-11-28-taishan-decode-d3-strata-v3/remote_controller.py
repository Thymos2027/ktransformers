"""Detached ABBA controller for Direction 3 Strata v3 (TP1/EP1/K32 + Public Datasets)."""
import hashlib
import json
import threading
import time
import traceback

import runtime_support as support
import d3_gate
import workload
from cleanup_policy import await_cleanup

core = support.core
core.RUN_ID = core.ROOT.name.removeprefix('dsv4-tp1-')
core.NAMES = {phase: f'dsv4-tp1-{core.RUN_ID}-{phase}' for phase in ('environment', *d3_gate.PHASES)}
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
        hgate = json.loads((core.ROOT / 'd3-strata-hardware-gate.json').read_text())
        if (
            exit_code != '0'
            or len(records) != 1
            or records[0]['extension_sha256'] != EXT_SHA
            or not kprobe.get('passed')
            or not hgate.get('passed')
        ):
            raise RuntimeError('Pinned environment / D3 Strata v3 hardware gate failed')
    finally:
        core.docker('stop', '-t', '3', core.NAMES['environment'], check=False)
        read_log('environment')


def run_phase(phase, frozen_cases, public_specs):
    core.status('loading', phase_id=phase)
    core.create_container(phase)
    try:
        core.wait_health(workload.BASE, core.NAMES[phase], 2400)
        log = read_log(phase)
        core.atomic(core.ROOT / f'{phase}-startup-audit.json', d3_gate.startup(log, phase))
        info = core.request(workload.BASE, '/server_info')
        core.atomic(core.ROOT / f'{phase}-server-info.json', info)
        core.atomic(core.ROOT / f'{phase}-capacity-audit.json', d3_gate.capacity(log, info))

        for case in frozen_cases:
            if workload.tokenize(core, case['messages'])['tokens'] != case['token_ids']:
                raise RuntimeError('Tokenization changed from frozen workload')

        # Tokenize unedited public dataset prompts identically across all 4 phases
        pub_ready = {}
        for spec in public_specs:
            toks = workload.tokenize(core, spec['messages'])['tokens']
            if len(toks) < 512 or len(toks) + spec['output_tokens'] > 8192:
                raise RuntimeError(f"Public prompt {spec['name']} token length {len(toks)} out of streaming/context bounds")
            pub_ready[spec['name']] = dict(
                name=spec['name'],
                dataset=spec['dataset'],
                uid=spec['uid'],
                prompt_tokens=len(toks),
                output_tokens=spec['output_tokens'],
                token_ids=toks,
            )

        # Short functional checks BEFORE long requests
        workload.functional(core, phase, False)

        # Ordered workload sequence per phase (3 unedited public datasets + 2 frozen 4K apples-to-apples):
        #   1) arena_coding_17    -> 1000  (100% COLD Req 1, Arena-Hard v2.0 English coding)
        #   2) longbench_qasper_3 -> 1000  (Natural Warm Req 2, LongBench scientific paper QA)
        #   3) prefill_4096       -> 1000  (Natural Warm Req 3, frozen 4K apples-to-apples)
        #   4) arena_zh_math_373  -> 1000  (Natural Warm Req 4, Arena-Hard v2.0 Chinese hard math switch)
        #   5) prefill_4096       -> 2000  (Long-Horizon 2K decode apples-to-apples)
        f4k = next(c for c in frozen_cases if c['prompt_tokens'] == 4096)
        p_code = pub_ready['arena_coding_17']
        p_qa = pub_ready['longbench_qasper_3']
        p_zh = pub_ready['arena_zh_math_373']

        schedule = [
            (p_code['name'], p_code['token_ids'], p_code['prompt_tokens'], 1000, 'cold_public_arena_coding'),
            (p_qa['name'], p_qa['token_ids'], p_qa['prompt_tokens'], 1000, 'warm_public_longbench_qasper'),
            ('prefill_4096', f4k['token_ids'], f4k['prompt_tokens'], 1000, 'warm_frozen_4k'),
            (p_zh['name'], p_zh['token_ids'], p_zh['prompt_tokens'], 1000, 'warm_public_arena_zh_math'),
            ('prefill_4096_out2000', f4k['token_ids'], f4k['prompt_tokens'], 2000, 'long_frozen_4k_2k'),
        ]

        recorded = []
        for idx, (cname, tids, ptoks, out_toks, tag) in enumerate(schedule):
            core.safe()
            core.status('measuring', phase_id=phase, case=cname, tag=tag, output_tokens=out_toks)
            snapshot(phase, f'{cname}-before')
            before_log = read_log(phase)
            result = workload.generate(core, tids, out_toks)
            result.update(
                phase=phase,
                arm='opt' if phase.startswith('opt') else 'base',
                case=cname,
                tag=tag,
                iteration=idx,
                kind='formal',
                output_tokens=out_toks,
            )
            try:
                result['timing_audit'] = d3_gate.validate_request(result, ptoks, out_toks)
                result['streaming_audit'] = d3_gate.audit_request(read_log(phase)[len(before_log):], phase, ptoks)
            except Exception as exc:
                result['audit_error'] = str(exc)
                workload.append(core, 'requests.jsonl', result)
                raise
            recorded.append(result)
            snapshot(phase, f'{cname}-after')

        try:
            workload.generate(core, [0, 128803, 16], 1)
        except Exception:
            pass

        full_log = read_log(phase)
        summaries = [
            ev for ev in d3_gate.parse_strata_events(full_log)
            if ev.get('event') == 'request_summary' and ev.get('decode_steps', 0) >= 900
        ]
        if len(summaries) == len(recorded):
            for rec, summ in zip(recorded, summaries):
                rec['strata_summary'] = summ
        for rec in recorded:
            workload.append(core, 'requests.jsonl', rec)

        d3_gate.startup(full_log, phase)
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
        frozen_cases = [next(c for c in value['prefill'] if c['prompt_tokens'] == 4096)]
        public_specs = json.loads((core.ROOT / 'public-workloads.json').read_text(encoding='utf-8'))['cases']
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
                prefill_opt=1,
                decode_fast_cb=1,
                strata_residency='v3',
                cache_numa=1,
                cache_experts=768,
                async_blockdim=16,
                phases=list(d3_gate.PHASES),
                original_final_state='stopped',
                npu5_workloads_retained=True,
            ),
        )
        probe()
        for phase in d3_gate.PHASES:
            run_phase(phase, frozen_cases, public_specs)
        rows = [json.loads(line) for line in (core.ROOT / 'requests.jsonl').read_text().splitlines()]
        summary = d3_gate.summarize(rows)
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

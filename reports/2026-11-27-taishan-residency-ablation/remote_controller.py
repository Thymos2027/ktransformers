"""Detached eight-load experiment; fail closed on invalid copies or cold formal work."""
import hashlib
import json
import threading
import time
import traceback
from pathlib import Path

import runtime_support as support
import prefill_gate
import workload
from finalize_evidence import finalize
from probe_contract import validate_probe
from resume_checkpoint import validate as validate_checkpoint, copy_verified

core = support.core
core.NAMES = {p: f'dsv4-tp2-{core.RUN_ID}-{p}' for p in ('environment', *prefill_gate.PHASES)}
core.DEADLINE = time.monotonic()+3*3600
FROZEN_SHA = '83584956389bd4d179c2ac78d8f6ff36fba3fb0adc736673c483e19d269de52f'


def read_log(phase):
    core.capture_logs(phase)
    return (core.LOGS/f'{phase}.log').read_text(errors='replace')


def probe():
    core.status('environment_probe')
    core.create_container('environment')
    try:
        code = core.docker('wait', core.NAMES['environment'], timeout=600)
        log = read_log('environment')
        validate_probe(code,log,core.ROOT,core.ALARM.is_set() or (core.ROOT/'abort.json').exists())
    finally:
        core.docker('stop','-t','3',core.NAMES['environment'],check=False)
        read_log('environment')


def request(phase, case, iteration, kind, flush_ids):
    core.safe()
    core.status('measuring' if kind != 'diagnostic' else 'diagnostic', phase_id=phase,
                case=case['name'], iteration=iteration, kind=kind, output_tokens=1000)
    support.snapshot(phase, f'{case["name"]}-{kind}-{iteration}-before')
    core.atomic(core.ROOT/'request-control.json', dict(kind=kind, case=case['name'], iteration=iteration))
    before = read_log(phase)
    result = workload.generate(core, case['token_ids'], 1000)
    result.update(phase=phase, mode=prefill_gate.MODES[phase[0]], case=case['name'],
                  iteration=iteration, kind=kind, diagnostic_only=kind=='diagnostic')
    target_file = 'diagnostic-requests.jsonl' if kind=='diagnostic' else 'requests.jsonl'
    try:
        result.update(prefill_gate.validate_request(result,case['prompt_tokens']))
        by_count = {e['completion_tokens']:e['seconds'] for e in result['token_events']}
        result['evaluation_257_1000_tpot_ms'] = (
            1000*(by_count[1000]-by_count[257])/743 if 257 in by_count else None)
        # Timed generation is complete. A short prefill drains any speculative extra
        # dispatch and writes the preceding audit, without scalar reads in decode.
        flush = workload.generate(core,flush_ids,1)
        workload.append(core,'flush-requests.jsonl',dict(phase=phase,case=case['name'],kind=kind,**flush))
        ready = json.loads((core.ROOT/'audit-ready.json').read_text())
        audit_path = core.ROOT/'audits'/ready['path'].split('/')[-1]
        audit = json.loads(audit_path.read_text())
        if audit['control'] != dict(kind=kind,case=case['name'],iteration=iteration):
            raise RuntimeError('Stale/mismatched completed request audit')
        result['ablation_audit'] = prefill_gate.audit_request(
            read_log(phase)[len(before):], phase, case['prompt_tokens'], audit, kind)
        result['audit_file'] = str(audit_path.relative_to(core.ROOT))
    except Exception as exc:
        result['audit_error'] = str(exc)
        workload.append(core,target_file,result)
        raise
    workload.append(core,target_file,result)
    support.snapshot(phase, f'{case["name"]}-{kind}-{iteration}-after')
    return result


def main(resume_from=None):
    core.LOGS.mkdir(exist_ok=True)
    guard,error,started,clean = None,None,False,False
    try:
        core.status('preflight')
        support.preflight()
        started = True
        guard = threading.Thread(target=core.watchdog,daemon=True)
        guard.start()
        frozen = core.ROOT/'frozen-workloads.json'
        if hashlib.sha256(frozen.read_bytes()).hexdigest() != FROZEN_SHA:
            raise RuntimeError('Frozen workload identity changed')
        value = json.loads(frozen.read_text())
        cases = [next(c for c in value['prefill'] if c['prompt_tokens']==n) for n in (1024,4096)]
        flush_ids = value['short'][0]['token_ids']
        core.prepare()
        core.atomic(core.ROOT/'bundle-sha256.json', {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in core.ROOT.iterdir() if p.suffix in ('.py','.sh','.md','.json')})
        core.atomic(core.ROOT/'benchmark-config.json', dict(
            image=core.IMAGE,sglang_commit=core.COMMIT,tp=1,ep=1,dp=1,physical_npu=2,
            experts=32,cpu_threads=96,threadpools=4,context=8192,chunk=8192,
            full_tokens=16384,swa_tokens=8192,graph='decode_only',prefill_stream=1,
            prefill_dynamic_resident=1,side_stream=1,output_tokens=1000,
            phases=list(prefill_gate.PHASES),independent_loads_per_arm=2,
            formal_requests=48,warmup_requests=16,diagnostic_requests=8,
            common_prepared_cache=True,prepared_cache_limit_mib=65536,
            fixed_calibration_steps=256,primary_fixed_evaluation_window='257-1000',
            fixed_calibration_same_prompts=True,online_interval=32,online_budget=8,
            formal_cold_preparation_allowed=False,shared_host=True,npu5_workloads_retained=True,
            original_final_state='stopped',results_require_review=True))
        probe()
        pending=list(prefill_gate.PHASES)
        if resume_from:
            core.status('validating_resume',source_root=str(resume_from))
            checkpoint=validate_checkpoint(Path(resume_from),core.ROOT)
            copy_verified(checkpoint,core.ROOT)
            pending=checkpoint['fresh_phases']
            # Reused logs and cleanup snapshots keep their original identities.
            # Cleanup must only capture containers actually created by this run.
            core.NAMES={p:core.NAMES[p] for p in ('environment',*pending)}
        for phase in pending:
            core.safe()
            core.status('loading_and_preparing',phase_id=phase)
            start = time.monotonic()
            (core.ROOT/'request-control.json').unlink(missing_ok=True)
            core.create_container(phase)
            try:
                core.wait_health(workload.BASE,core.NAMES[phase],3000)
                core.atomic(core.ROOT/f'{phase}-loading.json',dict(seconds=time.monotonic()-start))
                log = read_log(phase)
                core.atomic(core.ROOT/f'{phase}-startup-audit.json',prefill_gate.startup(log,phase))
                info = core.request(workload.BASE,'/server_info')
                core.atomic(core.ROOT/f'{phase}-server-info.json',info)
                core.atomic(core.ROOT/f'{phase}-capacity-audit.json',prefill_gate.capacity(log,info))
                for case in cases:
                    if workload.tokenize(core,case['messages'])['tokens'] != case['token_ids']:
                        raise RuntimeError('Frozen input tokenization changed')
                workload.functional(core,phase,False)
                for case in cases:
                    formal = []
                    for i in range(4):
                        row=request(phase,case,i,'warmup' if i==0 else 'formal',flush_ids)
                        if i:
                            formal.append(row)
                    if phase.endswith('0'):
                        diagnostic=request(phase,case,0,'diagnostic',flush_ids)
                        match=all(diagnostic['output_ids']==r['output_ids'] for r in formal)
                        core.atomic(core.ROOT/f'{phase}-{case["name"]}-diagnostic-history.json',
                            dict(passed=match,diagnostic_same_as_all_formal=match))
                        if not match:
                            raise RuntimeError('Diagnostic route history differs from formal outputs')
                final_log=read_log(phase)
                prefill_gate.startup(final_log,phase)
                if 'npu graph: True' not in final_log:
                    raise RuntimeError('Actual decode graph replay not confirmed')
                core.atomic(core.ROOT/f'{phase}-complete.json',dict(at=core.now(),passed=True))
            finally:
                core.docker('stop','-t','30',core.NAMES[phase],timeout=65,check=False)
                # Use the refreshed-state cleanup contract before the next load.
                if not support.cleanup():
                    raise RuntimeError('Phase cleanup verification failed')
                core.atomic(core.ROOT/f'{phase}-cleanup.json',json.loads((core.ROOT/'cleanup.json').read_text()))
        rows=[json.loads(l) for l in (core.ROOT/'requests.jsonl').read_text().splitlines()]
        core.atomic(core.ROOT/'summary.json',prefill_gate.summarize(rows,cases))
        core.status('measurements_complete',results_require_review=True)
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        core.atomic(core.ROOT/'failure.json',dict(at=core.now(),error=error,traceback=traceback.format_exc()))
        print(error,flush=True)
    finally:
        if started:
            try:
                clean=support.cleanup()
                if not clean:
                    error=(error+'; ' if error else '')+'cleanup verification failed'
            except Exception as exc:
                error=(error+'; ' if error else '')+f'cleanup error: {exc}'
        core.DONE.set()
        if guard:
            guard.join(timeout=25)
        alarm=core.ALARM.is_set() or (core.ROOT/'abort.json').exists()
        terminal='aborted_thermal_or_telemetry' if alarm else ('failed' if error else 'complete')
        core.status('finalizing',terminal_phase=terminal,error=error,cleanup_verified=clean)
    return finalize(core,terminal,error,clean)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume-from',type=Path)
    args=parser.parse_args()
    raise SystemExit(main(args.resume_from))

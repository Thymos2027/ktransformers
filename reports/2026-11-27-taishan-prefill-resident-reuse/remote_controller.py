"""Detached first-stage experiment; later strategies depend on reviewing this result."""
import hashlib
import json
import threading
import time
import traceback

import runtime_support as support
import prefill_gate
import workload
from finalize_evidence import finalize
from probe_contract import validate_probe

core=support.core
core.NAMES={p:f'dsv4-tp2-{core.RUN_ID}-{p}' for p in ('environment',*prefill_gate.PHASES)}
core.DEADLINE=time.monotonic()+3*3600


def read_log(phase):
    core.capture_logs(phase)
    return (core.LOGS/f'{phase}.log').read_text(errors='replace')


def snapshot(phase,stage):
    support.snapshot(phase,stage)
    path=core.ROOT/f'{phase}-{stage}-resources.json'
    value=json.loads(path.read_text())
    listing=core.docker('top',core.NAMES[phase],'-eo','pid,args')
    pids=[line.split()[0] for line in listing.splitlines() if 'sglang::scheduler' in line]
    value['scheduler_numa']={pid:core.run(['sudo','-n','numastat','-p',pid],check=False) for pid in pids}
    value['scheduler_status']={pid:core.run(['sudo','-n','cat',f'/proc/{pid}/status'],check=False) for pid in pids}
    core.atomic(path,value)


def request(phase,case,iteration,kind,flush_ids,reference):
    core.safe()
    count=1 if kind=='weight_check' else 1000
    core.status('weight_check' if count==1 else 'measuring',phase_id=phase,case=case['name'],
                iteration=iteration,kind=kind,output_tokens=count)
    snapshot(phase,f'{case["name"]}-{kind}-{iteration}-before')
    control=dict(kind='warmup' if kind=='weight_check' else kind,case=case['name'],iteration=iteration)
    if kind=='weight_check':control['verify_weights']=phase[0] in ('f','r')
    core.atomic(core.ROOT/'request-control.json',control)
    before=read_log(phase)
    result=workload.generate(core,case['token_ids'],count)
    result.update(phase=phase,case=case['name'],kind=kind,iteration=iteration)
    destination='weight-check-requests.jsonl' if kind=='weight_check' else 'requests.jsonl'
    try:
        if count==1000:
            result.update(prefill_gate.validate_request(result,case['prompt_tokens']))
        flush=workload.generate(core,flush_ids,1)
        workload.append(core,'flush-requests.jsonl',dict(phase=phase,case=case['name'],kind=kind,**flush))
        ready=json.loads((core.ROOT/'audit-ready.json').read_text())
        path=core.ROOT/'audits'/ready['path'].split('/')[-1]
        audit=json.loads(path.read_text())
        if audit['control']!=control:
            raise RuntimeError('Stale or mismatched request audit')
        result['ablation_audit']=prefill_gate.audit_request(
            read_log(phase)[len(before):],phase,case['prompt_tokens'],audit,kind)
        result['audit_file']=str(path.relative_to(core.ROOT))
        prefill_gate.check_output(result,reference)
        result['same_placement_output_verified']=True
    except Exception as exc:
        result['audit_error']=str(exc)
        workload.append(core,destination,result)
        raise
    workload.append(core,destination,result)
    snapshot(phase,f'{case["name"]}-{kind}-{iteration}-after')


def main():
    core.LOGS.mkdir(exist_ok=True)
    guard,error,started,clean=None,None,False,False
    try:
        core.status('preflight')
        support.preflight();started=True
        guard=threading.Thread(target=core.watchdog,daemon=True);guard.start()
        frozen=core.ROOT/'frozen-workloads.json'
        if hashlib.sha256(frozen.read_bytes()).hexdigest()!='83584956389bd4d179c2ac78d8f6ff36fba3fb0adc736673c483e19d269de52f':
            raise RuntimeError('Frozen input identity changed')
        value=json.loads(frozen.read_text())
        cases=[next(c for c in value['prefill'] if c['prompt_tokens']==n) for n in (1024,4096)]
        reference=json.loads((core.ROOT/'output-reference.json').read_text())
        flush_ids=value['short'][0]['token_ids']
        core.prepare()
        core.atomic(core.ROOT/'bundle-sha256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in core.ROOT.iterdir() if p.suffix in ('.py','.sh','.md','.json')})
        core.atomic(core.ROOT/'benchmark-config.json',dict(image=core.IMAGE,sglang_commit=core.COMMIT,
            tp=1,ep=1,dp=1,physical_npu=2,experts=32,cpu_threads=96,threadpools=4,
            context=8192,chunk=8192,full_tokens=16384,swa_tokens=8192,graph='decode_only',
            common_prepared_cache_bytes=45881982976,phases=list(prefill_gate.PHASES),
            formal_requests=36,warmup_requests=12,diagnostic_weight_checks=12,
            fixed_placement_unchanged=True,all_fixed_experts_verified=True,
            output_histories_must_match_reference=True,shared_host=True,quality_accepted=False))
        core.status('environment_probe');core.create_container('environment')
        try:
            code=core.docker('wait',core.NAMES['environment'],timeout=600)
            validate_probe(code,read_log('environment'),core.ROOT,
                           core.ALARM.is_set() or (core.ROOT/'abort.json').exists())
            check=json.loads((core.ROOT/'prefill-reuse-hardware-gate.json').read_text())
            if not check['passed'] or not check['gather_weights_scales_exact']:
                raise RuntimeError('Full-layer gather gate did not pass')
        finally:
            core.docker('stop','-t','3',core.NAMES['environment'],check=False)
            read_log('environment')
        for phase in prefill_gate.PHASES:
            core.safe();core.status('loading_and_preparing',phase_id=phase)
            start=time.monotonic();(core.ROOT/'request-control.json').unlink(missing_ok=True)
            core.create_container(phase)
            try:
                core.wait_health(workload.BASE,core.NAMES[phase],3000)
                core.atomic(core.ROOT/f'{phase}-loading.json',dict(seconds=time.monotonic()-start))
                log=read_log(phase)
                core.atomic(core.ROOT/f'{phase}-startup-audit.json',prefill_gate.startup(log,phase))
                info=core.request(workload.BASE,'/server_info')
                core.atomic(core.ROOT/f'{phase}-server-info.json',info)
                core.atomic(core.ROOT/f'{phase}-capacity-audit.json',prefill_gate.capacity(log,info))
                workload.functional(core,phase,False)
                for case in cases:
                    if workload.tokenize(core,case['messages'])['tokens']!=case['token_ids']:
                        raise RuntimeError('Frozen tokenization changed')
                    request(phase,case,0,'weight_check',flush_ids,reference)
                    for i in range(4):
                        request(phase,case,i,'warmup' if i==0 else 'formal',flush_ids,reference)
                log=read_log(phase);prefill_gate.startup(log,phase)
                if 'npu graph: True' not in log:
                    raise RuntimeError('Actual graph replay missing')
                core.atomic(core.ROOT/f'{phase}-complete.json',dict(passed=True,at=core.now()))
            finally:
                core.docker('stop','-t','30',core.NAMES[phase],timeout=65,check=False)
                if not support.cleanup():raise RuntimeError('Load cleanup did not pass')
                core.atomic(core.ROOT/f'{phase}-cleanup.json',json.loads((core.ROOT/'cleanup.json').read_text()))
        rows=[json.loads(l) for l in (core.ROOT/'requests.jsonl').read_text().splitlines()]
        core.atomic(core.ROOT/'summary.json',prefill_gate.summarize(rows,cases))
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        core.atomic(core.ROOT/'failure.json',dict(at=core.now(),error=error,traceback=traceback.format_exc()))
        print(error,flush=True)
    finally:
        if started:
            try:
                clean=support.cleanup()
                if not clean:error=(error+'; ' if error else '')+'cleanup verification failed'
            except Exception as exc:error=(error+'; ' if error else '')+f'cleanup error: {exc}'
        core.DONE.set()
        if guard:guard.join(timeout=25)
        alarm=core.ALARM.is_set() or (core.ROOT/'abort.json').exists()
        terminal='aborted_thermal_or_telemetry' if alarm else ('failed' if error else 'complete')
        core.status('finalizing',terminal_phase=terminal,error=error,cleanup_verified=clean)
    return finalize(core,terminal,error,clean)


if __name__=='__main__':raise SystemExit(main())

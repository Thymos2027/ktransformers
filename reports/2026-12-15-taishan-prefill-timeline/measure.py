"""One warm request per size per process. Level traces stay on the original blk path."""
import json
import re
import time
import timeline_analysis as analysis
import workload
import prefill_gate
import prior_gate

references = {}


def measure(driver, phase, cases, flush_ids):
    core = driver.core
    if phase=='clean':
        return restore_clean(core, cases)
    core.status('loading', phase_id=phase)
    core.create_container(phase)
    try:
        core.wait_health(workload.BASE, core.NAMES[phase], 2400)
        log = driver.read_log(phase)
        core.atomic(core.ROOT/f'{phase}-startup-audit.json', prefill_gate.startup(log, phase))
        info = core.request(workload.BASE, '/server_info')
        core.atomic(core.ROOT/f'{phase}-capacity-audit.json', prefill_gate.capacity(log, info))
        core.atomic(core.ROOT/f'{phase}-server-info.json', info)
        serial = 0
        for case in cases:
            n = case['prompt_tokens']
            if workload.tokenize(core, case['messages'])['tokens'] != case['token_ids']:
                raise ValueError('Frozen input changed')
            driver.snapshot(phase, f'{n}-before')
            modes = (['warmup','event','event','Level0','Level1'] if phase=='trace'
                     else ['warmup',phase,phase])
            for i, mode in enumerate(modes):
                serial += 1
                core.safe()
                tag = f'{phase}-{n}-{i}-{mode}'
                core.status('measuring', phase_id=phase, tag=tag, output_tokens=1)
                before = driver.read_log(phase)
                arm = dict(mode=mode, tag=tag, tokens=n)
                if phase=='trace' and i:
                    core.atomic(core.ROOT/'trace-arm.json', arm)
                row = workload.generate(core, case['token_ids'], 1)
                row.update(phase=phase, mode=mode, iteration=i, tag=tag,
                           kind='formal' if i else 'warmup', audit=dict(passed=False))
                try:
                    if phase=='profile':
                        flush=workload.generate(core, flush_ids, 1)
                        workload.append(core,'flush-requests.jsonl',dict(serial=serial,**flush))
                        data=json.loads((core.ROOT/'profiles'/f'request-{serial:04d}.json').read_text())
                        row['audit'].update(analysis.stage_metrics(data,n,1000*row['server_prefill_seconds']))
                    if phase=='trace' and i:
                        data=json.loads((core.ROOT/(tag+'.json')).read_text())
                        if any(data[k]!=v for k,v in arm.items()):
                            raise ValueError('Trace identity changed')
                        row['audit'].update(analysis.check_events(data))
                        if mode.startswith('Level'):
                            core.status('checking_trace',tag=tag)
                            trace=analysis.inspect_trace(core.ROOT,tag,mode,core.safe)
                            core.atomic(core.ROOT/(tag+'-audit.json'),trace)
                            row['audit']['trace']=trace
                    after=driver.read_log(phase)
                    if not after.startswith(before):
                        raise RuntimeError('Log discontinuity')
                    delta=after[len(before):]
                    if re.search(r'107020|Traceback|Scheduler hit an exception|'+prior_gate.FALLBACK, delta):
                        raise RuntimeError('Runtime failure or fallback in '+tag)
                    layers=[(int(a),int(b)) for a,b in re.findall(prior_gate.AUDIT,delta)]
                    if layers!=[(j,n) for j in range(43)] or 'inline resident:' not in delta:
                        raise ValueError('Incomplete streaming or residency in '+tag)
                    if row['output_ids']!=references.setdefault(n,row['output_ids']):
                        raise ValueError('First token differs from clean warmup')
                    row['audit'].update(passed=True, layers=43)
                finally:
                    workload.append(core,'requests.jsonl',row)
            driver.snapshot(phase,f'{n}-after')
        prefill_gate.startup(driver.read_log(phase),phase)
    finally:
        driver.stop_phase(phase)


def restore_clean(core, cases):
    import hashlib
    source=core.ROOT.parent/'dsv4-tp2-prefill-timeline-20261215-115033'
    raw=(source/'requests.jsonl').read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    if digest!='c11d3c710c6719f7aec5711adab42401536a8e2e2787fd25de44d3f7ed1cd3d2':
        raise ValueError('Source requests changed')
    for name in ('candidate.json','frozen-workloads.json','launch.sh','workload.py','benchmark-config.json','trace_window.py'):
        if (source/name).read_bytes()!=(core.ROOT/name).read_bytes():
            raise RuntimeError('Baseline input mismatch: '+name)
    prefill_gate.startup((source/'logs/clean.log').read_text(errors='replace'),'clean')
    rows=[r for r in map(json.loads,raw.splitlines()) if r['phase']=='clean']
    plan=[(case,i) for case in cases for i in range(3)]
    if len(rows)!=len(plan):
        raise ValueError('Incomplete clean phase')
    for (case,i),r in zip(plan,rows):
        n=case['prompt_tokens']
        if (r['payload']['input_ids']!=case['token_ids'] or r['iteration']!=i or
                r['usage']!={'prompt_tokens':n,'completion_tokens':1} or
                not r['audit']['passed'] or r['audit']['layers']!=43 or
                r['output_ids']!=references.setdefault(n,r['output_ids'])):
            raise ValueError('Invalid clean record')
        workload.append(core,'requests.jsonl',dict(r,source_run=source.name))
    core.atomic(core.ROOT/'reused.json',dict(source=str(source),requests_sha256=digest,clean_rows=len(rows)))

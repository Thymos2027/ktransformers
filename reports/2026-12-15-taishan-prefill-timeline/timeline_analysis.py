"""Post-request trace checks. Never treat kernel sums as elapsed time."""
from collections import Counter
import csv
import json
import math
import statistics
import time

STAGES = ['h2d_ns', 'ascendc_kernel_ns', 'post_rearrange_transpose_ns', 'format_cast_nz_copy_ns']


def stage_metrics(payload, n, server_ms):
    p = payload['prefill']
    if (payload['prompt_tokens'] != n or p['layers_profiled'] != 43
            or len(p['per_layer_total_ns']) != 43 or min(p['per_layer_total_ns']) <= 0
            or payload['resident_counts'] != [32]*43):
        raise ValueError('Incomplete staged prefill or unexpected residency')
    # Overlap scheduling can run a trailing decode before the one-token finish is observed.
    # Its counters live outside prefill.stages_ns. Never subtract them from the server timer.
    dec=payload['decode']
    steps=dec['dispatches']
    if (steps not in (0,1) or dec['callbacks'] != 43*steps
            or dec['total_routes'] != 258*steps or dec['layer_routes'] != [6*steps]*43
            or [s['count'] for s in dec['layer_sync']] != [steps]*43):
        raise ValueError(f"Inconsistent trailing decode: {steps} steps, {dec['callbacks']} callbacks")

    stages = p['stages_ns']
    if any(stages[key] <= 0 for key in STAGES):
        raise ValueError('Missing stage')
    weight = sum(stages[k] for k in STAGES) / 1e6
    return dict(trailing_decode_steps=steps, trailing_callbacks=dec['callbacks'], stages_ms={k[:-3]: v/1e6 for k,v in stages.items()},
                weight_ms=weight, weight_pct_server=100*weight/server_ms)


def check_events(data):
    layers = data['layers']
    if [x['layer'] for x in layers] != list(range(43)):
        raise ValueError('Layer sequence mismatch')
    for item in layers:
        for k in ('h2d_ms','convert_ms'):
            if not math.isfinite(item[k]) or item[k] <= 0:
                raise ValueError('Invalid event interval')
    h = sum(x['h2d_ms'] for x in layers)
    c = sum(x['convert_ms'] for x in layers)
    return dict(h2d_ms=h, convert_ms=c, weight_ms=h+c, forward_ms=data['forward_ms'],
                start_ms=data['start_ms'], stop_ms=data['stop_ms'],
                weight_pct_forward=100*(h+c)/data['forward_ms'])


def allow_trace_reader(parent):
    """The root container can create 0750/0640 exports. Match the run controller's group."""
    import os
    import subprocess
    for d in parent.glob('*_ascend_pt'):
        if d.is_symlink() or d.resolve().parent != parent.resolve():
            raise ValueError('Unexpected export directory')
        if os.access(d, os.R_OK | os.X_OK):
            continue
        gid = str(os.getgid())
        # Restrict traversal and file access to the exported summary and trace of this run.
        for kind, names in [('d', ('*_ascend_pt','ASCEND_PROFILER_OUTPUT')),
                            ('f', ('trace_view.json','profiler_info*.json','kernel_details.csv','analyse.done'))]:
            expr = []
            for name in names:
                if expr:
                    expr.append('-o')
                expr.extend(['-name',name])
            subprocess.run(['sudo','-n','find',str(d),'-xdev','-maxdepth','2','-type',kind,
                            '(',*expr,')','-exec','chgrp',gid,'{}','+'],check=True,timeout=20)


def inspect_trace(root, tag, level, safe):
    parent = root/'prof_out'/tag
    allow_trace_reader(parent)
    deadline = time.monotonic()+300
    while True:
        safe()
        files = list(parent.rglob('trace_view.json'))
        if len(files)==1 and files[0].stat().st_size and (files[0].parent/'analyse.done').exists():
            break
        if time.monotonic() > deadline:
            if len(files)==1 and files[0].stat().st_size:
                break
            raise TimeoutError('Missing trace for '+tag)
        time.sleep(2)
    trace = files[0]
    info = json.loads(next(parent.rglob('profiler_info*.json')).read_text())
    exp = info['config']['experimental_config']
    if exp['_profiler_level'] != level:
        raise ValueError('Profiler level mismatch')
    events = json.loads(trace.read_bytes())
    if isinstance(events,dict):
        events=events['traceEvents']
    procs={e['pid']:e['args']['name'] for e in events if e.get('name')=='process_name'}
    hardware=Counter()
    for e in events:
        if procs.get(e.get('pid'))=='Ascend Hardware' and e.get('ph')=='X':
            hardware[e['name']]+=1
    if not hardware:
        raise ValueError('No device timeline in '+str(trace))
    kernels=Counter()
    csvfile=trace.parent/'kernel_details.csv'
    if csvfile.exists():
        with csvfile.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                kernels[row['Name']] += float(row['Duration(us)'])/1000
    return dict(trace=str(trace.relative_to(root)), trace_bytes=trace.stat().st_size,
                trace_records=len(events), processes=list(procs.values()),
                device_tasks=sum(hardware.values()), top_tasks=hardware.most_common(30),
                copy_tasks={k:v for k,v in hardware.items() if 'memcpy' in k.lower()},
                top_kernel_work_ms=kernels.most_common(35), level=level,
                cann=info.get('cann_version'), torch_npu=info.get('torch_npu_version'))


def summarize(rows,cases):
    result={}
    for case in cases:
        n=case['prompt_tokens']
        groups={}
        for mode,count in [('clean',2),('profile',2),('event',2),('Level0',1),('Level1',1)]:
            items=[r for r in rows if r['mode']==mode and r['kind']=='formal' and r['usage']['prompt_tokens']==n]
            if len(items)!=count or any(not r['audit']['passed'] for r in items):
                raise ValueError(f'Incomplete results {n} {mode}')
            metrics=dict(server_ms=[1000*r['server_prefill_seconds'] for r in items],
                         ttft_ms=[1000*r['ttft_seconds'] for r in items])
            for key in ('weight_ms','forward_ms','h2d_ms','convert_ms','start_ms','stop_ms'):
                if key in items[0]['audit']:
                    metrics[key]=[r['audit'][key] for r in items]
            groups[mode]={k:statistics.median(vals) for k,vals in metrics.items()}
        for mode,m in groups.items():
            if 'weight_ms' in m:
                denom='forward_ms' if mode.startswith('Level') else 'server_ms'
                m['weight_pct']=100*m['weight_ms']/m[denom]
                m['denominator']=denom
            if 'forward_ms' in m:
                m['forward_vs_event_pct']=100*(m['forward_ms']/groups['event']['forward_ms']-1)
            if not mode.startswith('Level'):
                m['server_vs_clean_pct']=100*(m['server_ms']/groups['clean']['server_ms']-1)
        result[n]=groups
    return dict(groups=result,first_token_parity=True,results_require_review=True,
                note='Level TTFT/server timings include profiler lifecycle. Event conversion spans also include chunk preparation and possible idle gaps.')

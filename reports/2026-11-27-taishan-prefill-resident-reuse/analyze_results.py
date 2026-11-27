"""Summarize independently reviewed starts without hiding valid slow samples."""
import datetime as dt
import json
from pathlib import Path
import statistics as stats
import sys


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def lines(path):return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def analyze(run):
    root=run/'remote'
    if not read(run/'reviewed-results.json')['passed']:
        raise ValueError('Independent raw evidence review must pass before analysis')
    rows=lines(root/'requests.jsonl');checks=lines(root/'weight-check-requests.jsonl')
    functional=lines(root/'functional-observations.jsonl')
    cases=[]
    for case in ('prefill_1024','prefill_4096'):
        result=dict(case=case,arms={})
        for arm in ('a','f','r'):
            selected=[r for r in rows if r['kind']=='formal' and r['case']==case and r['phase'][0]==arm]
            if len(selected)!=6:raise ValueError('Expected six formal samples per arm and input')
            starts={}
            metric_names=('ttft_seconds','server_prefill_seconds','tpot_ms',
                          'decode_tokens_per_second','total_seconds')
            for suffix in ('0','1'):
                phase=arm+suffix;s=[r for r in selected if r['phase']==phase]
                if len(s)!=3:raise ValueError('Expected three formal samples per independent load')
                starts[phase]={k:stats.median(r[k] for r in s) for k in metric_names}
                starts[phase]['window_tpot_ms']={k:stats.median(r['window_tpot_ms'][k] for r in s)
                                                for k in s[0]['window_tpot_ms']}
            audits=[r['ablation_audit']['audit'] for r in selected]
            result['arms'][arm]=dict(start_medians=starts,
                metrics={k:stats.median(v[k] for v in starts.values()) for k in metric_names},
                observed_ranges={k:[min(r[k] for r in selected),max(r[k] for r in selected)]
                                 for k in ('ttft_seconds','tpot_ms','total_seconds')},
                request_metrics=[{k:r[k] for k in ('phase','iteration','ttft_seconds','tpot_ms','total_seconds')}
                                 for r in selected],
                cost=dict(expert_h2d_bytes=stats.median(a['expert_h2d_bytes'] for a in audits),
                          fixed_apply_ms=stats.median(a['fixed_apply_ms'] for a in audits),
                          cache_misses=sum(a['cache_misses'] for a in audits)),
                distinct_output_histories=len({tuple(r['output_ids']) for r in selected}))
        result['comparisons']={}
        for old in ('a','f'):
            old_metrics=result['arms'][old]['metrics'];new_metrics=result['arms']['r']['metrics']
            result['comparisons']['r_vs_'+old]={k:dict(difference=new_metrics[k]-old_metrics[k],
                percent=100*(new_metrics[k]/old_metrics[k]-1)) for k in metric_names}
        result['same_fixed_output_history']=len({tuple(r['output_ids']) for r in rows
            if r['case']==case and r['phase'][0] in ('f','r')})==1
        cases.append(result)
    resources=[]
    for phase in ('a0','f0','r0','r1','f1','a1'):
        snapshot=read(root/f'{phase}-prefill_1024-formal-1-before-resources.json')
        resources.append(dict(phase=phase,loading_seconds=read(root/f'{phase}-loading.json')['seconds'],
            sampled_at=snapshot['at'],running_containers=snapshot['running_containers'],
            scheduler_numa=snapshot.get('scheduler_numa'),scheduler_status=snapshot.get('scheduler_status'),
            interpretation='Process NUMA views may include shared or repeated mappings; not exclusive physical RAM'))
    thermal=lines(run/'thermal.jsonl');valid=[r for r in thermal if 'cards' in r]
    checked=[c['ablation_audit']['audit']['weight_check'] for c in checks
             if c['ablation_audit']['audit']['weight_check'] is not None]
    started=dt.datetime.fromisoformat(read(run/'background-launch.json')['started_at'])
    completed=dt.datetime.fromisoformat(read(root/'status.json')['at'])
    value=dict(cases=cases,aggregation='Median per independent start, then median across two starts',
        per_start_comparisons=read(run/'reviewed-results.json')['per_start_comparisons'],
        timing=dict(formal_requests=sum(r['kind']=='formal' for r in rows),
            warmup_requests=sum(r['kind']=='warmup' for r in rows),
            performance_output_ids=sum(len(r['output_ids']) for r in rows),
            observed_notifications=sum(len(r['token_events']) for r in rows),
            notification_jumps=sum(r['event_token_jumps'] for r in rows),
            workflow_wall_minutes=(completed-started).total_seconds()/60),
        physical_checks=dict(requests=len(checks),full_fixed_set_checks=len(checked),
            experts_per_check=1376,bytes_per_check=1376*25182208,
            milliseconds_range=[min(c['milliseconds'] for c in checked),max(c['milliseconds'] for c in checked)],
            milliseconds_median=stats.median(c['milliseconds'] for c in checked),
            excluded_from_performance=True),
        functional=dict(requests=len(functional),answer_matches=sum(r['answer_matches'] for r in functional),
            scope='Short ordinary-path probes; full task quality remains unaccepted'),
        thermal=dict(samples=len(thermal),errors=sum('error' in r for r in thermal),
            max_c={n:max(r['cards'][n]['temperature_c'] for r in valid) for n in ('2','5')},
            min_fan_rpm=min(v for r in valid for v in r['fans'].values())),
        resources=resources,quality_accepted=False,
        limitations=['Two same-prompt calibrated synthetic inputs; not held-out generalization.',
            'Two independent loads per arm; NPU5 background workloads and NUMA placement changed.',
            'Remaining f/r decode differences cannot be attributed solely to a one-time upload removal.',
            'All arms keep the 42.73 GiB prepared cache; no RAM/HBM capacity saving measured.',
            'All valid formal samples, including slow TTFT observations, are retained.'])
    (run/'cost-and-performance-analysis.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    return value


if __name__=='__main__':
    value=analyze(Path(sys.argv[1]))
    print(json.dumps({k:v for k,v in value.items() if k!='resources'},indent=2))

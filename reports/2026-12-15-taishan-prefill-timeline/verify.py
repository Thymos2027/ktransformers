"""Recompute the report from archived controller outputs. Raw device traces live on TaiShan."""
import hashlib
import json
from pathlib import Path
import statistics

from timeline_analysis import check_events, stage_metrics, summarize

here = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()]


def require(ok, what):
    if not ok:
        raise RuntimeError(what)


def verify(run):
    root = run / 'remote'
    state = load(root / 'status.json')
    require(state['phase']=='complete' and state['cleanup_verified'], 'Run not complete')
    require(load(root/'cleanup.json')['passed'], 'Cleanup')
    manifest = load(root / 'artifact-manifest.json')
    for rel, expected in manifest.items():
        require(hashlib.sha256((root/rel).read_bytes()).hexdigest()==expected, rel)
    require(load(root/'candidate.json')['after']==load(root/'deployed-source-sha256.json'), 'Source identity')
    old = load(root/'reused.json')
    prior = run.parent / old['source'].split('dsv4-tp2-')[-1] / 'remote'
    require(hashlib.sha256((prior/'requests.jsonl').read_bytes()).hexdigest()==old['requests_sha256'], 'Prior request digest')
    rows=lines(root/'requests.jsonl')
    require([dict(r, source_run=Path(old['source']).name) for r in lines(prior/'requests.jsonl') if r['phase']=='clean']==rows[:6], 'Prior clean identity')
    cases={c['prompt_tokens']:c for c in load(root/'frozen-workloads.json')['prefill'] if c['prompt_tokens'] in (1024,4096)}
    require(len(rows)==22 and len({r['tag'] for r in rows})==22, 'Missing or duplicate requests')
    ids={}
    serial=0
    for r in rows:
        n=r['usage']['prompt_tokens']
        a=r['audit']
        require(r['payload']['input_ids']==cases[n]['token_ids'] and r['usage']['completion_tokens']==len(r['output_ids'])==1, 'Input or output length')
        require(ids.setdefault(n,r['output_ids'])==r['output_ids'], 'Token mismatch')
        require(a['passed'] and a['layers']==43, 'Layer audit')
        meta=r['meta_info']
        wall=meta['prefill_finished_time']-meta['forward_entry_time']
        require(wall==r['server_prefill_seconds'] and wall>0,'Server timer')
        metrics={}
        if r['phase']=='profile':
            serial+=1
            metrics=stage_metrics(load(root/'profiles'/f'request-{serial:04d}.json'),n,wall*1000)
        if r['phase']=='trace' and r['kind']=='formal':
            metrics=check_events(load(root/(r['tag']+'.json')))
        require(all(a[k]==v for k,v in metrics.items()),r['tag'])
    summary=summarize(rows,list(cases.values()))
    require(json.loads(json.dumps(summary))==load(root/'summary.json'), 'Remote summary mismatch')
    stages={}
    for n in cases:
        items=[r['audit']['stages_ms'] for r in rows if r['mode']=='profile' and r['usage']['prompt_tokens']==n]
        stages[n]={k:statistics.mean(i[k] for i in items) for k in items[0]}
    therm=[x for x in lines(run/'thermal.jsonl') if 'cards' in x]
    return dict(run=run.name, clean_source=old['source'], checked_files=len(manifest),
                requests=len(rows), token_ids=ids, cleanup_verified=True,
                trailing_callbacks=[r['audit']['trailing_callbacks'] for r in rows if r['phase']=='profile'],
                npu2_peak_c=max(x['cards']['2']['temperature_c'] for x in therm),
                fan_min_rpm=min(min(x['fans'].values()) for x in therm),
                staged_ms=stages, groups=summary['groups'],
                trace_paths=[r['audit']['trace']['trace'] for r in rows if 'trace' in r['audit']])


if __name__=='__main__':
    run = here/'runs'/load(here/'launch.json')['id']
    result=verify(run)
    audits=lines(run/'audit.jsonl')
    require(len(audits)==4 and {a['trace'] for a in audits}==set(result['trace_paths']), 'Trace paths')
    for a in audits:
        require(a['event_records']==129 and a['gmm_tasks']==86 and len(a['layers'])==43, 'Incomplete trace')
        require(a['max_event_diff_ms']<0.01, 'Device markers disagree with Event')
        n,level=a['tag'].split('-')[1::2]
        group=result['groups'][int(n)][level]
        require(group['forward_ms']==a['forward_ms'], 'Mismatched window')
        group['device_work_ms']=a['work_ms']
        group['device_weight_union_ms']=a['weight_union_ms']
        group['device_weight_busy_pct']=a['weight_busy_pct']
        group['trace_sha256']=a['sha256']
    (here/'device-layers.json').write_text(json.dumps(audits,indent=2)+'\n',encoding='utf8')
    (here/'result-summary.json').write_text(json.dumps(result,indent=2)+'\n', encoding='utf8')
    print(json.dumps(result,indent=2))

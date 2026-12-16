"""Read profiler exports in the run directory. Print only compact derived evidence."""
from collections import Counter
from pathlib import Path
from decimal import Decimal
import hashlib
import json

PATTERN = ['mxfp4_fused_blk', 'aclnnCat_SliceAiCore_Slice', 'aclnnCat_SliceAiCore_Slice',
           'aclnnCat_ConcatD_ConcatD', 'aclnnInplaceCopy_CastAiCore_Cast',
           'aclnnInplaceCopy_TransposeAiCore_Transpose', 'aclnnInplaceCopy_CastAiCore_Cast',
           'trans_TransData_1', 'trans_TransData_2', 'MEMCPY_ASYNC',
           'aclnnInplaceCopy_CastAiCore_Cast', 'MEMCPY_ASYNC']


def audit(p):
    raw=p.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    trace=json.loads(raw)
    events=trace if isinstance(trace,list) else trace['traceEvents']
    pid=next(x['pid'] for x in events if x.get('name')=='process_name' and x['args']['name']=='Ascend Hardware')
    tasks=[e for e in events if e.get('ph')=='X' and e['pid']==pid]
    for e in tasks:
        e['t']=int(Decimal(str(e['ts']))*1000)
    tasks.sort(key=lambda e:e['t'])
    tag=p.parents[2].name
    marks=json.loads(Path(tag+'.json').read_bytes())
    streams=Counter(e['tid'] for e in tasks if e['name']=='mxfp4_fused_blk')
    if len(streams)!=1 or sum(streams.values())!=43*16:
        raise ValueError((tag,'Unexpected MXFP4 work',streams))
    stream=next(iter(streams))
    hw=[e for e in tasks if e['tid']==stream]
    idx=[i for i,e in enumerate(hw) if e['name']=='EVENT_RECORD']
    if len(idx)!=129:
        raise ValueError((tag,'Missing event anchors',len(idx)))
    totals=Counter()
    intervals=[]
    layers=[]
    for k in range(43):
        i,j,l=idx[k*3:k*3+3]
        copies=[t for t in hw[i+1:j] if t['name']!='PLACE_HOLDER_SQE']
        conversion=[t for t in hw[j+1:l] if t['name']!='PLACE_HOLDER_SQE']
        if [x['name'] for x in copies]!=['MEMCPY_ASYNC']*51:
            raise ValueError((tag,k,'H2D',Counter(x['name'] for x in copies)))
        if [x['name'] for x in conversion]!=PATTERN*16:
            raise ValueError((tag,k,'convert',Counter(x['name'] for x in conversion)))
        work=Counter()
        for t,kind in zip(copies+conversion,['h2d']*51+(['ascendc']+['rearrange']*6+['nz_copy']*5)*16):
            work[kind]+=float(t['dur'])/1000
            intervals.append((t['t'], t['t']+round(float(t['dur'])*1000)))
        totals.update(work)
        layers.append(dict(layer=k, **work, device_begin_ms=(hw[i]['t']-tasks[0]['t'])/1e6,
                           event_span_ms=(hw[l]['t']-hw[i]['t'])/1e6))
    end=busy=0
    for a,b in sorted(intervals):
        busy+=max(b-max(a,end),0)
        end=max(b,end)
    f=marks['forward_ms']
    return dict(trace=str(p),sha256=digest,tag=tag,device_tasks=len(tasks),stream=stream,
                event_records=len(idx),h2d_tasks=51*43,conversion_chunks=43*16,
                gmm_tasks=sum('GroupedMatmul' in x['name'] for x in tasks),
                forward_ms=f,work_ms=dict(totals),weight_union_ms=busy/1e6,
                weight_busy_pct=busy/1e4/f,span_ms=sum(l['event_span_ms'] for l in layers),
                max_event_diff_ms=max(abs(x['event_span_ms']-y['h2d_ms']-y['convert_ms'])
                                      for x,y in zip(layers,marks['layers'])),layers=layers)


if __name__=='__main__':
    for p in sorted(Path('prof_out').glob('*/**/ASCEND_PROFILER_OUTPUT/trace_view.json')):
        print(json.dumps(audit(p)))

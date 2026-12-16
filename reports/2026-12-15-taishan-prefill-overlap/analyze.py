"""Durations use local device timestamps. Rank clocks are never mixed."""
from collections import Counter,defaultdict
from decimal import Decimal
import json


def union(spans):
    out=[]
    for a,b in sorted(spans):
        if b<=a:
            continue
        if not out or out[-1][1]<a:
            out.append((a,b))
        else:
            out[-1]=(out[-1][0],max(out[-1][1],b))
    return out


def duration(spans):
    return sum(b-a for a,b in union(spans))


def intersection(x,y):
    return duration(x)+duration(y)-duration(x+y)


def analyze(path,k):
    trace=json.loads(path.read_bytes())
    events=trace if isinstance(trace,list) else trace['traceEvents']
    pid=next(e['pid'] for e in events if e.get('name')=='process_name' and e['args']['name']=='Ascend Hardware')
    streams=defaultdict(list)
    for e in events:
        if e.get('ph')!='X' or e['pid']!=pid:
            continue
        start=int(Decimal(str(e['ts']))*1000)
        streams[e['tid']].append((start,start+round(float(e['dur'])*1000),e['name']))
    for ts in streams.values():
        ts.sort(key=lambda t:t[0])
    def kernel(t):
        return 'mxfp4_fused_blk_nz' in t[2].lower()
    def copy(t):
        return 'MEMCPY' in t[2].upper()
    compute=max(streams,key=lambda tid:sum(map(kernel,streams[tid])))
    if len(streams)<2:
        raise RuntimeError('Incomplete hardware streams')
    dma=max((s for s in streams if s!=compute),key=lambda s:sum(b-a for a,b,n in streams[s] if 'MEMCPY' in n.upper()))
    kernels=[t[:2] for t in streams[compute] if kernel(t)]
    copies=[t[:2] for t in streams[dma] if copy(t)]
    waits=[t[:2] for t in streams[compute] if t[2]=='EVENT_WAIT']
    gmm=[t[:2] for t in streams[compute] if 'GroupedMatmul' in t[2]]
    count=43*k//8
    if not copies or not kernels:
        raise ValueError('No copies or MXFP4 kernels in trace')
    other=[t[:2] for t in streams[compute] if not kernel(t) and not copy(t) and
           not any(key in t[2].upper() for key in ('WAIT','NOTIFY','EVENT','RECORD','PLACE_HOLDER','PROFILING'))]
    done=[t[0] for t in streams[dma] if t[2]=='EVENT_RECORD']
    result=dict(compute_stream=compute,h2d_stream=dma,chunks=len(kernels),expected_chunks=count,
                copy_tasks=len(copies),dma_records=len(done),gmm_tasks=len(gmm),wait_tasks=len(waits),
                h2d_ms=duration(copies)/1e6,convert_ms=duration(kernels)/1e6,
                overlap_ms=intersection(copies,kernels)/1e6,
                overlap_pct=100*intersection(copies,kernels)/duration(copies),
                nonconvert_h2d_ms=(duration(copies)-intersection(copies,kernels))/1e6,
                h2d_gmm_ms=intersection(copies,gmm)/1e6,h2d_other_main_ms=intersection(copies,other)/1e6,
                h2d_main_event_wait_ms=intersection(copies,waits)/1e6,
                streams={tid:Counter(t[2] for t in tasks).most_common(12) for tid,tasks in streams.items()})
    if len(kernels)==len(done)==count and all(d<=t[0]+1000 for d,t in zip(done,kernels)):
        gaps=[(kernels[i-1][1],d) for i,d in enumerate(done) if i%(k//8) and d>kernels[i-1][1]]
        result.update(intra_layer_dependency_gap_ms=duration(gaps)/1e6,
                      intra_layer_gap_h2d_ms=intersection(copies,gaps)/1e6)
    result['coverage_ok']=len(kernels)==count and len(gmm)==86 and len(done)==count
    return result

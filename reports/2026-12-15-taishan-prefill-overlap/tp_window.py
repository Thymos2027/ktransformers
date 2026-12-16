"""Both TP ranks arm at one target prefill. No per-layer synchronizations."""
from functools import wraps
from pathlib import Path
import json
import time
import os
from trace_window import make_profiler

ROOT=Path('/experiment')
layers=None


def note(layer,n,ring,jobs,has_d2d):
    if layers is not None:
        layers.append(dict(layer=layer,experts=n,ring=ring,jobs=len(jobs),
                           h2d_bytes=sum(int(j[1]) for j in jobs),resident_d2d=has_d2d))


def rendezvous(tag,rank,point):
    (ROOT/f'{tag}-{rank}-{point}').touch()
    other=ROOT/f'{tag}-{1-rank}-{point}'
    end=time.monotonic()+360
    while not other.exists():
        if time.monotonic()>end or (ROOT/'abort.json').exists():
            raise RuntimeError('Rank timeout '+point)
        time.sleep(0.01)


def profile_extend(fn):
    @wraps(fn)
    def call(self,forward_batch,*args,**kwargs):
        global layers
        if self.is_draft_worker or forward_batch.forward_mode.is_decode():
            return fn(self,forward_batch,*args,**kwargs)
        rank=int(self.ps.tp_rank)
        arm=ROOT/f'arm-{rank}.json'
        if not arm.exists():
            return fn(self,forward_batch,*args,**kwargs)
        cfg=json.loads(arm.read_text())
        tag=cfg['tag']
        if forward_batch.input_ids.numel()!=cfg['tokens']:
            return fn(self,forward_batch,*args,**kwargs)
        arm.rename(ROOT/f'{tag}-{rank}.armed')
        import torch
        clock=time.perf_counter_ns
        prof=make_profiler('Level1', ROOT/'prof_out'/tag/f'rank{rank}')
        torch.npu.synchronize()
        rendezvous(tag,rank,'ready')
        t0=clock()
        prof.start()
        t1=clock()
        rendezvous(tag,rank,'started')
        layers=[]
        begin=clock()
        result=fn(self,forward_batch,*args,**kwargs)
        torch.npu.synchronize()
        end=clock()
        captured=layers
        layers=None
        rendezvous(tag,rank,'drained')
        t2=clock()
        prof.stop()
        t3=clock()
        metrics=dict(**cfg,rank=rank,forward_ms=(end-begin)/1e6,start_ms=(t1-t0)/1e6,
                     stop_ms=(t3-t2)/1e6,layers=captured)
        (ROOT/f'{tag}-{rank}.json').write_text(json.dumps(metrics,indent=2))
        rendezvous(tag,rank,'exported')
        return result
    return call

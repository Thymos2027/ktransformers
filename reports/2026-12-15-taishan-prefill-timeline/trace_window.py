"""One scheduler, TP1 only. Observe the real blk path without synchronizing per layer."""
from functools import wraps
from pathlib import Path
import json
import os
import time

ROOT = Path('/experiment')
ARM = ROOT / 'trace-arm.json'
active = None


def mark(layer, point):
    if active is not None:
        events, seen = active
        if len(seen) != 3 * layer + point:
            raise RuntimeError(f'Unexpected blk ordering: {layer}, {point}')
        events[layer][point].record()
        seen.append((layer, point))


def make_profiler(level, output):
    import torch_npu
    p = torch_npu.profiler
    kw = dict(profiler_level=getattr(p.ProfilerLevel, level), data_simplification=True)
    if level == 'Level1':
        kw.update(aic_metrics=p.AiCMetrics.PipeUtilization, l2_cache=False)
    output.mkdir(parents=True, exist_ok=False)
    return p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                     with_stack=False, record_shapes=False, profile_memory=False,
                     experimental_config=p._ExperimentalConfig(**kw),
                     on_trace_ready=p.tensorboard_trace_handler(str(output)))


def trace_forward(fn):
    if os.getenv('STEP0_PHASE') != 'trace':
        return fn

    @wraps(fn)
    def forward(self, forward_batch, *args, **kwargs):
        global active
        if self.is_draft_worker or not ARM.exists() or forward_batch.forward_mode.is_decode():
            return fn(self, forward_batch, *args, **kwargs)
        arm = json.loads(ARM.read_text())
        n = int(forward_batch.input_ids.numel())
        if n != arm['tokens']:
            return fn(self, forward_batch, *args, **kwargs)
        tag, level = arm['tag'], arm['mode']
        ARM.rename(ROOT / (tag + '.armed'))
        import torch
        clock = time.perf_counter_ns
        events = [[torch.npu.Event(enable_timing=True) for _ in range(3)] for _ in range(43)]
        seen = []
        prof = None if level == 'event' else make_profiler(level, ROOT / 'prof_out' / tag)
        torch.npu.synchronize()
        t0 = clock()
        if prof is not None:
            prof.start()
        active = events, seen
        t1 = clock()
        try:
            out = fn(self, forward_batch, *args, **kwargs)
            torch.npu.synchronize()
            t2 = clock()
        finally:
            active = None
        # A failed forward exits the disposable worker. Do not stop on a poisoned device.
        if prof is not None:
            prof.stop()
        t3 = clock()
        if len(seen) != 129:
            raise RuntimeError(f'Expected 129 marks, got {len(seen)}')
        layers = [dict(layer=i, h2d_ms=a.elapsed_time(b), convert_ms=b.elapsed_time(c))
                  for i,(a,b,c) in enumerate(events)]
        data = dict(**arm, layers=layers, start_ms=(t1-t0)/1e6, forward_ms=(t2-t1)/1e6,
                    stop_ms=(t3-t2)/1e6, sync_at_window_edges_only=True)
        (ROOT / (tag + '.json')).write_text(json.dumps(data, indent=2))
        return out
    return forward

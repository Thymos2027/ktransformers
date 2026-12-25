"""Same single-device GMM shapes as TP1 or one TP2 rank. No TP collectives."""
import json, math
import torch
from kernels import make_w8a8_layer, make_w4a8_layer, run_w8a8, run_w4a8, bench_graph_fn

device = torch.device("npu:0")
torch.npu.set_device(device)
torch.manual_seed(20261224)

def test(precision, k, width):
    make, run = (make_w8a8_layer, run_w8a8) if precision == 'w8' else (make_w4a8_layer, run_w4a8)
    layers = [make(k, 4096, width, device) for _ in range(10)]
    for mode in ('packed', 'pad0', 'pad0_hit'):
        for n in (1, 10):
            for rep, seq in enumerate(((3, 4, 5, 6), (6, 5, 4, 3), (4, 5, 3, 6))):
                for m in seq:
                    x = torch.randn((m if mode == 'packed' else 6, 4096), dtype=torch.bfloat16, device=device)
                    groups = []
                    for j in range(n):
                        counts = [0] * k
                        for a in range(m):
                            slot = 1 + (j * 7 + a * 5) % (k - 1)
                            counts[0 if mode == 'pad0_hit' and a == 0 else slot] += 1
                        counts[0] += 0 if mode == 'packed' else 6 - m
                        assert sum(counts) == x.shape[0]
                        groups.append(torch.tensor(counts, dtype=torch.int64, device=device))
                    def graph():
                        for j in range(n):
                            out = run(x, *layers[j], groups[j])
                        return out
                    us = 1000 * bench_graph_fn(graph, n_warmup=12, n_iters=80) / n
                    assert math.isfinite(us) and us > 0
                    print("GMM_RESULT", json.dumps(dict(precision=precision, k=k, width=width,
                          mode=mode, layers=n, rep=rep, active=m, us_per_layer=us)), flush=True)

for args in (('w8', 32, 2048), ('w4', 80, 2048), ('w4', 160, 1024)):
    torch.npu.empty_cache()
    test(*args)

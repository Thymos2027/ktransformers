"""Stage 0 Single-Layer EP2 Streaming Gate (M=64 and M=16384):
Verify masked EP2 E=128 I=2048 _streaming_fused_experts + AllReduce vs single-card full E=256 I=2048.
Checks numerical accuracy (cosine, rel_l2, max_abs) and verifies zero overflow at large M=16384.
"""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401

ROOT = Path('/experiment')
E_GLOBAL, H, I = 256, 4096, 2048


def run_worker(rank: int, mode: str):
    torch.set_num_threads(4)
    torch.npu.set_device(rank)
    dev = torch.device(f'npu:{rank}')
    torch.npu.config.allow_internal_format = True
    os.environ['KT_PREFILL_OPT_NUMA_PAIRS'] = '0,1;2,3'
    os.environ['KT_PREFILL_OPT_NUMA_PAIR'] = '0,1' if rank == 0 else '2,3'

    from sglang.srt.layers.moe import kt_prefill_opt as opt
    from sglang.srt.layers.moe import kt_stream_prefill as stream

    stream._remember_dims(E_GLOBAL, H, I, 43)
    dual = (mode == 'ep2')
    ep_size = 2 if dual else 1
    ep_rank = rank if dual else 0
    e_local = E_GLOBAL // ep_size

    if dual:
        dist.init_process_group(
            'hccl',
            init_method='file:///experiment/hccl-ep2-gate.store',
            rank=rank,
            world_size=2,
            timeout=dt.timedelta(seconds=120),
        )

    stream._SLOT.clear()
    stream._SLOT_RESERVED = False
    stream.reserve_slot(e_local, H, I, dev)

    # Convert layer 0 with opt.stream_layer_weights
    w13, s13, w2, s2 = opt.stream_layer_weights(0, dev, ep_rank=ep_rank, ep_size=ep_size)
    torch.npu.synchronize()

    # Timing check (3 warm + 5 measured)
    timings = []
    for step in range(8):
        if dual:
            dist.barrier()
        torch.npu.synchronize()
        t0 = time.perf_counter_ns()
        w13, s13, w2, s2 = opt.stream_layer_weights(0, dev, ep_rank=ep_rank, ep_size=ep_size)
        torch.npu.synchronize()
        t1 = time.perf_counter_ns()
        if step >= 3:
            timings.append((t1 - t0) / 1e6)

    cases = {}
    for M in (64, 16384):
        g = torch.Generator().manual_seed(20261130 + M)
        x = (torch.randn((M, H), generator=g) * 0.02).to(dev, torch.bfloat16)
        # Uniform random top-6 routes across all 256 experts
        scores = torch.randn((M, E_GLOBAL), generator=g)
        top_vals, top_idx = torch.topk(scores, 6, dim=-1)
        weights = torch.softmax(top_vals, dim=-1).to(dev, torch.bfloat16)
        ids = top_idx.to(dev, torch.int32)

        if dual:
            dist.barrier()
        torch.npu.synchronize()
        tg0 = time.perf_counter_ns()
        if dual:
            ep_start = ep_rank * e_local
            ep_end = ep_start + e_local
            in_shard = (ids >= ep_start) & (ids < ep_end)
            l_ids = torch.where(in_shard, ids - ep_start, torch.zeros_like(ids))
            l_w = torch.where(in_shard, weights, torch.zeros_like(weights))
            out = stream._streaming_fused_experts(x, w13, s13, w2, s2, l_w, l_ids, 6, e_local)
            dist.all_reduce(out)
        else:
            out = stream._streaming_fused_experts(x, w13, s13, w2, s2, weights, ids, 6, E_GLOBAL)
        torch.npu.synchronize()
        tg1 = time.perf_counter_ns()

        if not torch.isfinite(out).all().item():
            raise RuntimeError(f'Non-finite output in mode={mode} rank={rank} M={M}')
        out_cpu = out.cpu().contiguous()
        sha = hashlib.sha256(out_cpu.view(torch.uint8).numpy()).hexdigest()
        torch.save(out_cpu, ROOT / f'gate_{mode}_r{rank}_m{M}.pt')
        cases[str(M)] = dict(
            gmm_ms=round((tg1 - tg0) / 1e6, 3),
            sha256=sha,
            l2=round(float(out_cpu.float().norm().item()), 6),
        )

    rec = dict(
        mode=mode,
        rank=rank,
        e_local=e_local,
        convert_total_ms_med=round(sorted(timings)[len(timings) // 2], 2),
        cases=cases,
    )
    (ROOT / f'gate_{mode}_r{rank}.json').write_text(json.dumps(rec, indent=2) + '\n')
    print(f'[EP2 GATE] {mode} r{rank}: {json.dumps(rec)}', flush=True)
    if dual:
        dist.destroy_process_group()


def main():
    # Remove stale store
    store = ROOT / 'hccl-ep2-gate.store'
    if store.exists():
        store.unlink()

    # 1. Single-card reference on rank 0
    mp.spawn(run_worker, args=('single',), nprocs=1)
    # 2. EP2 dual-card on ranks 0 & 1
    mp.spawn(run_worker, args=('ep2',), nprocs=2)

    s0 = json.loads((ROOT / 'gate_single_r0.json').read_text())
    e0 = json.loads((ROOT / 'gate_ep2_r0.json').read_text())
    e1 = json.loads((ROOT / 'gate_ep2_r1.json').read_text())

    compare = {}
    all_ok = True
    for M in ('64', '16384'):
        t_s = torch.load(ROOT / f'gate_single_r0_m{M}.pt').double()
        t_0 = torch.load(ROOT / f'gate_ep2_r0_m{M}.pt').double()
        r0_r1_exact = e0['cases'][M]['sha256'] == e1['cases'][M]['sha256']
        diff = t_0 - t_s
        rel_l2 = float(diff.norm().item() / max(t_s.norm().item(), 1e-12))
        cos = float(torch.nn.functional.cosine_similarity(t_0.reshape(-1), t_s.reshape(-1), dim=0).item())
        max_abs = float(diff.abs().max().item())
        # BF16 AllReduce rounds each rank's partial sum to BF16 (1 ULP ~ 0.0039-0.0078)
        ok = r0_r1_exact and rel_l2 < 0.005 and cos > 0.9999
        all_ok = all_ok and ok
        compare[M] = dict(
            r0_r1_byte_exact=r0_r1_exact,
            rel_l2=round(rel_l2, 7),
            cosine=round(cos, 8),
            max_abs=round(max_abs, 7),
            passed=ok,
        )

    summary = dict(passed=all_ok, single=s0, ep2_r0=e0, ep2_r1=e1, compare=compare)
    (ROOT / 'ep2-gate-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('[EP2 GATE SUMMARY]', json.dumps(summary, indent=2), flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == '__main__':
    main()

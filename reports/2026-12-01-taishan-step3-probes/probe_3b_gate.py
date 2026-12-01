"""Stage 0 Single-Layer EP2 Compact Routing Gate (M = 64, 16384, 31540):
Compares:
  - single:       Single-card full E=256 I=2048 reference
  - ep2_zero:     Existing EP2 E=128 I=2048 with weight=0 dummy-to-expert-0 routing
  - ep2_compact1: Explicit in_shard compaction -> top_k=1 init_routing -> gmm1/swiglu/gmm2 -> index_add_
  - ep2_compact2: npu_moe_init_routing_v2 native active_expert_range=[ep_start, ep_end] (if supported)
Checks numerical equivalence (r0_r1_byte_exact, rel_l2, cosine, max_abs vs single and ep2_zero)
and measures exact single-layer GMM time reduction across 5 timed runs.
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
M_LIST = (64, 16384, 31540)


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
    dual = (mode != 'single')
    ep_size = 2 if dual else 1
    ep_rank = rank if dual else 0
    e_local = E_GLOBAL // ep_size

    if dual:
        dist.init_process_group(
            'hccl',
            init_method=f'file:///experiment/hccl-3b-{mode}.store',
            rank=rank,
            world_size=2,
            timeout=dt.timedelta(seconds=120),
        )

    stream._SLOT.clear()
    stream._SLOT_RESERVED = False
    stream.reserve_slot(e_local, H, I, dev)
    w13, s13, w2, s2 = opt.stream_layer_weights(0, dev, ep_rank=ep_rank, ep_size=ep_size)
    torch.npu.synchronize()

    cases = {}
    for M in M_LIST:
        g = torch.Generator().manual_seed(20261201 + M)
        x = (torch.randn((M, H), generator=g) * 0.02).to(dev, torch.bfloat16)
        scores = torch.randn((M, E_GLOBAL), generator=g)
        top_vals, top_idx = torch.topk(scores, 6, dim=-1)
        weights = torch.softmax(top_vals, dim=-1).to(dev, torch.bfloat16)
        ids = top_idx.to(dev, torch.int32)

        def run_once():
            if mode == 'single':
                return stream._streaming_fused_experts(x, w13, s13, w2, s2, weights, ids, 6, E_GLOBAL)
            ep_start = ep_rank * e_local
            if mode == 'ep2_zero':
                ep_end = ep_start + e_local
                in_shard = (ids >= ep_start) & (ids < ep_end)
                l_ids = torch.where(in_shard, ids - ep_start, torch.zeros_like(ids))
                l_w = torch.where(in_shard, weights, torch.zeros_like(weights))
                out = stream._streaming_fused_experts(x, w13, s13, w2, s2, l_w, l_ids, 6, e_local)
            elif mode == 'ep2_compact1':
                out = stream._streaming_fused_experts_ep2_compact(
                    x, w13, s13, w2, s2, weights, ids, ep_start, e_local, mode='compact_v1'
                )
            elif mode == 'ep2_compact2':
                out = stream._streaming_fused_experts_ep2_compact(
                    x, w13, s13, w2, s2, weights, ids, ep_start, e_local, mode='compact_v2'
                )
            else:
                raise ValueError(mode)
            dist.all_reduce(out)
            return out

        try:
            # 2 warmup + 5 timed
            out = None
            times_ms = []
            for it in range(7):
                if dual:
                    dist.barrier()
                torch.npu.synchronize()
                t0 = time.perf_counter_ns()
                out = run_once()
                torch.npu.synchronize()
                t1 = time.perf_counter_ns()
                if it >= 2:
                    times_ms.append((t1 - t0) / 1e6)
            if not torch.isfinite(out).all().item():
                raise RuntimeError(f'Non-finite output in mode={mode} rank={rank} M={M}')
            out_cpu = out.cpu().contiguous()
            sha = hashlib.sha256(out_cpu.view(torch.uint8).numpy()).hexdigest()
            torch.save(out_cpu, ROOT / f'gate3b_{mode}_r{rank}_m{M}.pt')
            cases[str(M)] = dict(
                ok=True,
                gmm_ms_med=round(sorted(times_ms)[len(times_ms) // 2], 3),
                gmm_ms_all=[round(v, 3) for v in times_ms],
                sha256=sha,
                l2=round(float(out_cpu.float().norm().item()), 6),
            )
        except Exception as exc:
            cases[str(M)] = dict(ok=False, error=repr(exc))
            print(f'[3B GATE ERR] mode={mode} r{rank} M={M}: {exc!r}', flush=True)

    rec = dict(mode=mode, rank=rank, e_local=e_local, cases=cases)
    (ROOT / f'gate3b_{mode}_r{rank}.json').write_text(json.dumps(rec, indent=2) + '\n')
    print(f'[3B GATE] {mode} r{rank}: {json.dumps(rec)}', flush=True)
    if dual:
        dist.destroy_process_group()


def main():
    modes = [('single', 1), ('ep2_zero', 2), ('ep2_compact1', 2), ('ep2_compact2', 2)]
    for mode, nprocs in modes:
        store = ROOT / f'hccl-3b-{mode}.store'
        if store.exists():
            store.unlink()
        mp.spawn(run_worker, args=(mode,), nprocs=nprocs)

    res = {}
    for mode, nprocs in modes:
        res[mode] = [json.loads((ROOT / f'gate3b_{mode}_r{r}.json').read_text()) for r in range(nprocs)]

    compare = {}
    for M in [str(m) for m in M_LIST]:
        t_s = torch.load(ROOT / f'gate3b_single_r0_m{M}.pt').double()
        t_z = torch.load(ROOT / f'gate3b_ep2_zero_r0_m{M}.pt').double()
        mc = {'single_ms': res['single'][0]['cases'][M]['gmm_ms_med']}
        for mode in ('ep2_zero', 'ep2_compact1', 'ep2_compact2'):
            c0 = res[mode][0]['cases'][M]
            c1 = res[mode][1]['cases'][M]
            if not (c0.get('ok') and c1.get('ok')):
                mc[mode] = dict(ok=False, err0=c0.get('error'), err1=c1.get('error'))
                continue
            t_m = torch.load(ROOT / f'gate3b_{mode}_r0_m{M}.pt').double()
            diff_s = t_m - t_s
            diff_z = t_m - t_z
            rel_s = float(diff_s.norm().item() / max(t_s.norm().item(), 1e-12))
            rel_z = float(diff_z.norm().item() / max(t_z.norm().item(), 1e-12))
            cos_s = float(torch.nn.functional.cosine_similarity(t_m.reshape(-1), t_s.reshape(-1), dim=0).item())
            max_z = float(diff_z.abs().max().item())
            exact_r01 = c0['sha256'] == c1['sha256']
            mc[mode] = dict(
                ok=True,
                r0_ms=c0['gmm_ms_med'],
                r1_ms=c1['gmm_ms_med'],
                r0_r1_byte_exact=exact_r01,
                rel_l2_vs_single=round(rel_s, 7),
                cos_vs_single=round(cos_s, 8),
                rel_l2_vs_zero=round(rel_z, 7),
                max_abs_vs_zero=round(max_z, 7),
                exact_vs_zero=(c0['sha256'] == res['ep2_zero'][0]['cases'][M]['sha256']),
                passed=bool(exact_r01 and rel_s < 0.005 and cos_s > 0.9999),
            )
        compare[M] = mc

    # Determine best passing compact mode
    best_mode = None
    best_32k_ms = 1e9
    for mode in ('ep2_compact1', 'ep2_compact2'):
        if all(compare[str(m)].get(mode, {}).get('passed') for m in M_LIST):
            ms = compare['31540'][mode]['r0_ms']
            if ms < best_32k_ms:
                best_32k_ms = ms
                best_mode = 'compact_v1' if mode == 'ep2_compact1' else 'compact_v2'

    summary = dict(
        passed=bool(best_mode is not None),
        best_compact_mode=best_mode,
        compare=compare,
    )
    (ROOT / 'probe3b-gate-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('[3B GATE SUMMARY]', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()

"""TaiShan Stage 0: single-layer EP sharding and isolated HCCL timing."""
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
import torch_npu  # registers NPU and HCCL backends


ROOT = Path('/experiment')
WIDTH = 4096


def save(name, value):
    target = ROOT / name
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(target)
    print(name, json.dumps(value), flush=True)


def digest(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def rank_device(rank):
    torch.set_num_threads(4)
    torch.npu.set_device(rank)
    return torch.device(f'npu:{rank}')


def init_group(rank, label):
    dist.init_process_group('hccl', init_method=f'file:///experiment/hccl-{label}.store',
                            rank=rank, world_size=2, timeout=dt.timedelta(seconds=150))


def convert(rank, dual):
    nodes = (0, 1) if rank == 0 else (2, 3)
    os.environ['KT_PREFILL_OPT_NUMA_PAIR'] = ','.join(map(str, nodes))
    device = rank_device(rank)
    torch.npu.config.allow_internal_format = True
    from sglang.srt.layers.moe import kt_prefill_opt as opt
    from sglang.srt.layers.moe import kt_stream_prefill as stream

    full_e, h, i = 256, WIDTH, 2048
    stream._remember_dims(full_e, h, i, 43)
    read_layer = stream._gguf_layer_blocks
    blocks = read_layer(0)
    if [b.shape for b in blocks] != [(256, 2048, 2176)] * 2 + [(256, 4096, 1088)]:
        raise RuntimeError(f'Unexpected GGUF shapes: {[b.shape for b in blocks]}')
    experts = full_e // 2 if dual else full_e
    if dual:
        offset = rank * experts

        def read_shard(layer):
            return tuple(b[offset:offset + experts] for b in read_layer(layer))

        stream._gguf_layer_blocks = read_shard
        init_group(rank, 'ep2')

    slot13 = torch_npu.npu_format_cast(torch.empty((experts, h, 2 * i), dtype=torch.int8, device=device), 29)
    slot2 = torch_npu.npu_format_cast(torch.empty((experts, i, h), dtype=torch.int8, device=device), 29)
    opt._ensure_numa_prefetch(experts, h, i)
    samples = []
    for step in range(9):
        if dual:
            dist.barrier()
        torch.npu.synchronize()
        start = time.perf_counter_ns()
        parity = opt.fill_stage_numa(0, experts, h, i)
        staged = time.perf_counter_ns()
        w13, s13, w2, s2 = opt.convert_layer_async_pinned(
            opt._numa_pf['w13'][parity], opt._numa_pf['w2'][parity], slot13, slot2, h, i, device)
        torch.npu.synchronize()
        end = time.perf_counter_ns()
        if step >= 2:
            samples.append(dict(stage_ms=(staged - start) / 1e6, convert_ms=(end - staged) / 1e6,
                                total_ms=(end - start) / 1e6))
        elif step == 1:
            print(f'rank={rank} experts={experts} completed conversion warm-up', flush=True)

    # Hash each 128-expert slice in logical tensor order after copying the NZ slots to the host.
    shards = {}
    host_weights = tuple(t.cpu() for t in (w13, s13, w2, s2))
    for shard in ([rank] if dual else [0, 1]):
        k = 0 if dual else shard * 128
        shard_hashes = {name: digest(t[k:k + 128]) for name, t in
                        zip(('w13', 's13', 'w2', 's2'), host_weights)}
        generator = torch.Generator().manual_seed(573 + shard)
        hidden = (torch.randn((8, h), generator=generator) * 0.02).to(device, torch.bfloat16)
        local = torch.randperm(128, generator=generator)[:48].reshape(8, 6)
        ids = (local + k).to(device, torch.int32)
        weights = torch.full((8, 6), 1.0 / 6.0, dtype=torch.bfloat16, device=device)
        out = stream._streaming_fused_experts(hidden, w13, s13, w2, s2, weights, ids, 6, experts)
        if not torch.isfinite(out).all().item():
            raise RuntimeError(f'Non-finite GMM result for expert shard {shard}')
        shard_hashes['gmm'] = digest(out)
        shards[shard] = shard_hashes

    save(f'{"ep2" if dual else "single"}-rank{rank}.json', dict(
        rank=rank, nodes=opt._numa_pf['nodes'], experts=experts, hidden=h, intermediate=i,
        packed_bytes=experts * 3 * h * i * 17 // 32, samples=samples, hashes=shards))
    if dual:
        dist.destroy_process_group()


def measure_collectives(rank):
    device = rank_device(rank)
    init_group(rank, 'measure')
    for rows, calls, modes in ((1, 90, ('graph', 'eager')),
                               (1024, 43, ('eager',)),
                               (4096, 43, ('eager', 'graph'))):
        # Keep one dependent chain of zero reductions and a final nonzero sentinel.
        # Zero stays representable across replays, even for long in-place chains.
        chain = torch.zeros((rows, WIDTH), dtype=torch.bfloat16, device=device)
        sentinel = torch.empty_like(chain)

        def collectives():
            for _ in range(calls - 1):
                dist.all_reduce(chain)
            dist.all_reduce(sentinel)

        def prepare():
            sentinel.fill_(rank + 1)
            dist.barrier()
            torch.npu.synchronize()

        for mode in modes:
            print(f'rank={rank} starting {mode} {rows}x{WIDTH} x{calls}', flush=True)
            prepare()
            collectives()
            torch.npu.synchronize()
            invoke = collectives
            if mode == 'graph':
                prepare()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=torch.npu.Stream(device=device)):
                    collectives()
                invoke = graph.replay

            samples = []
            for step in range(12):
                prepare()
                start = time.perf_counter_ns()
                invoke()
                torch.npu.synchronize()
                end = time.perf_counter_ns()
                if step >= 3:
                    samples.append((end - start) / 1e6)
                if not (torch.all(sentinel == 3).item() and torch.count_nonzero(chain).item() == 0):
                    raise RuntimeError(f'HCCL result differs: rank={rank} rows={rows} mode={mode}')
            save(f'hccl-{mode}-{rows}-rank{rank}.json', dict(
                rank=rank, rows=rows, width=WIDTH, dtype='bf16', per_collective_bytes=rows * WIDTH * 2,
                calls=calls, samples_ms=samples, result_verified=True))
    dist.destroy_process_group()


if __name__ == '__main__':
    phase = sys.argv[1]
    if phase == 'single':
        convert(0, False)
    elif phase == 'ep2':
        mp.spawn(convert, args=(True,), nprocs=2)
    elif phase == 'hccl':
        mp.spawn(measure_collectives, nprocs=2)
    else:
        raise ValueError(phase)

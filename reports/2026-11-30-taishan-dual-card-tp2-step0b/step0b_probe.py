"""TaiShan Stage 0b: TP2 (E=256, H=4096, I_local=1024) sharding, exactness, numerical gate, and timing."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # registers NPU and HCCL backends

ROOT = Path('/experiment')
FULL_E = 256
WIDTH = 4096
FULL_I = 2048
TOP_K = 6
TEST_TOKENS = 64
SEED = 20261130
FP4_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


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
    dist.init_process_group(
        'hccl',
        init_method=f'file:///experiment/hccl-{label}.store',
        rank=rank,
        world_size=2,
        timeout=dt.timedelta(seconds=150),
    )


def make_test_inputs(device):
    gen = torch.Generator().manual_seed(SEED)
    hidden = (torch.randn((TEST_TOKENS, WIDTH), generator=gen) * 0.02).to(torch.bfloat16)
    logits = torch.randn((TEST_TOKENS, FULL_E), generator=gen)
    topk_vals, topk_ids = torch.topk(logits, TOP_K, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).to(torch.bfloat16)
    return (
        hidden.to(device),
        topk_ids.to(device, torch.int32),
        topk_weights.to(device, torch.bfloat16),
    )


def dequant_mxfp4_blocks(raw_u8: np.ndarray) -> np.ndarray:
    """Dequantize GGUF block_mxfp4 tensor of shape (..., nb*17) -> float32 (..., nb*32)."""
    *lead, n17 = raw_u8.shape
    nb = n17 // 17
    b = raw_u8.reshape(*lead, nb, 17)
    sc = (b[..., 0].astype(np.uint32) << 23).view(np.float32)  # (..., nb)
    codes = b[..., 1:17]  # (..., nb, 16)
    lo = FP4_LUT[codes & 0xF]
    hi = FP4_LUT[(codes >> 4) & 0xF]
    vals = np.concatenate([lo, hi], axis=-1) * sc[..., None]  # (..., nb, 32)
    return vals.reshape(*lead, nb * 32)


def compute_fp32_reference(gate_blk, up_blk, down_blk, hidden_bf16, ids_i32, weights_bf16):
    """Exact FP32 MoE reference directly from raw GGUF MXFP4 blocks for active experts only."""
    x = hidden_bf16.cpu().to(torch.float32)
    ids = ids_i32.cpu().numpy()
    w = weights_bf16.cpu().to(torch.float32)
    out = torch.zeros_like(x)
    active = np.unique(ids)
    for e in active:
        mask = (ids == e)
        tok_idx, k_idx = np.where(mask)
        xe = x[tok_idx]  # [m, H]
        wg = torch.from_numpy(dequant_mxfp4_blocks(gate_blk[e]))  # [I, H]
        wu = torch.from_numpy(dequant_mxfp4_blocks(up_blk[e]))    # [I, H]
        wd = torch.from_numpy(dequant_mxfp4_blocks(down_blk[e]))  # [H, I]
        g = xe @ wg.t()
        u = xe @ wu.t()
        act = torch.nn.functional.silu(g) * u
        ye = act @ wd.t()
        out[tok_idx] += ye * w[tok_idx, k_idx].unsqueeze(-1)
    return out


def compare_tensors(a: torch.Tensor, b: torch.Tensor):
    af = a.cpu().to(torch.float32).reshape(-1)
    bf = b.cpu().to(torch.float32).reshape(-1)
    diff = af - bf
    cos = float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    rel_l2 = float((diff.norm() / bf.norm().clamp_min(1e-12)).item())
    max_abs = float(diff.abs().max().item())
    mean_abs = float(diff.abs().mean().item())
    return dict(cosine=cos, rel_l2=rel_l2, max_abs=max_abs, mean_abs=mean_abs)


def build_only():
    import kt_prefill_opt as opt
    opt.get_lib()
    opt.get_copy_lib()
    print('Built libmxfp4fast.so and libkthostcopy.so successfully', flush=True)


def run_single():
    os.environ['KT_PREFILL_OPT_NUMA_PAIR'] = '0,1'
    os.environ['KT_PREFILL_OPT_COPY_THREADS'] = '24'
    device = rank_device(0)
    torch.npu.config.allow_internal_format = True

    import kt_prefill_opt as opt
    from sglang.srt.layers.moe import kt_stream_prefill as stream

    stream._remember_dims(FULL_E, WIDTH, FULL_I, 43)
    gate_blk, up_blk, down_blk = stream._gguf_layer_blocks(0)
    if [b.shape for b in (gate_blk, up_blk, down_blk)] != [(256, 2048, 2176), (256, 2048, 2176), (256, 4096, 1088)]:
        raise RuntimeError(f'Unexpected GGUF shapes: {[b.shape for b in (gate_blk, up_blk, down_blk)]}')

    slot13 = torch_npu.npu_format_cast(torch.empty((FULL_E, WIDTH, 2 * FULL_I), dtype=torch.int8, device=device), 29)
    slot2 = torch_npu.npu_format_cast(torch.empty((FULL_E, FULL_I, WIDTH), dtype=torch.int8, device=device), 29)
    opt._ensure_numa_prefetch(FULL_E, WIDTH, FULL_I, copy_threads=24, numa_pair='0,1')

    samples = []
    for step in range(9):
        torch.npu.synchronize()
        start = time.perf_counter_ns()
        par = opt.fill_stage_numa(0, FULL_E, WIDTH, FULL_I, tp_rank=0, tp_size=1, copy_threads=24, numa_pair='0,1')
        staged = time.perf_counter_ns()
        w13, s13, w2, s2 = opt.convert_layer_async_pinned(
            opt._numa_pf['w13'][par], opt._numa_pf['w2'][par], slot13, slot2, WIDTH, FULL_I, device
        )
        torch.npu.synchronize()
        end = time.perf_counter_ns()
        if step >= 2:
            samples.append(dict(stage_ms=(staged - start) / 1e6, convert_ms=(end - staged) / 1e6,
                                total_ms=(end - start) / 1e6))

    # 1. Regression hashes matching Step 0 EP2 halves (experts 0..127 and 128..255)
    w13_cpu, s13_cpu, w2_cpu, s2_cpu = (t.cpu() for t in (w13, s13, w2, s2))
    ep_halves = {}
    for shard in (0, 1):
        k = shard * 128
        ep_halves[str(shard)] = {
            'w13': digest(w13_cpu[k:k + 128]),
            's13': digest(s13_cpu[k:k + 128]),
            'w2': digest(w2_cpu[k:k + 128]),
            's2': digest(s2_cpu[k:k + 128]),
        }

    # 2. Exact TP2 reference slices for w13/s13
    tp2_w13_ref = {}
    half_i = FULL_I // 2
    for r in (0, 1):
        g0 = r * half_i
        u0 = FULL_I + r * half_i
        w13_slice = torch.cat([w13_cpu[:, :, g0:g0 + half_i], w13_cpu[:, :, u0:u0 + half_i]], dim=-1)
        s13_slice = torch.cat([s13_cpu[:, g0:g0 + half_i], s13_cpu[:, u0:u0 + half_i]], dim=-1)
        tp2_w13_ref[str(r)] = dict(w13=digest(w13_slice), s13=digest(s13_slice))

    # 3. Single-card W8A8 GMM + FP32 reference on M=64 tokens
    hidden, ids, weights = make_test_inputs(device)
    out = stream._streaming_fused_experts(hidden, w13, s13, w2, s2, weights, ids, TOP_K, FULL_E)
    torch.npu.synchronize()
    if not torch.isfinite(out).all().item():
        raise RuntimeError('Non-finite single-card GMM output')
    out_cpu = out.cpu()
    fp32_ref = compute_fp32_reference(gate_blk, up_blk, down_blk, hidden, ids, weights)
    torch.save(out_cpu, ROOT / 'single-gmm.pt')
    torch.save(fp32_ref, ROOT / 'fp32-ref-gmm.pt')

    single_vs_fp32 = compare_tensors(out_cpu, fp32_ref)
    save('single-rank0.json', dict(
        rank=0,
        nodes=list(opt._numa_pf['nodes']),
        copy_threads=24,
        experts=FULL_E,
        hidden=WIDTH,
        intermediate=FULL_I,
        packed_bytes=FULL_E * 3 * WIDTH * FULL_I * 17 // 32,
        samples=samples,
        ep_halves=ep_halves,
        tp2_w13_ref=tp2_w13_ref,
        single_vs_fp32=single_vs_fp32,
        gmm_digest=digest(out_cpu),
    ))


def run_tp2_worker(rank):
    numa_pair = '0,1' if rank == 0 else '2,3'
    os.environ['KT_PREFILL_OPT_NUMA_PAIR'] = numa_pair
    device = rank_device(rank)
    torch.npu.config.allow_internal_format = True

    import kt_prefill_opt as opt
    from sglang.srt.layers.moe import kt_stream_prefill as stream

    i_local = FULL_I // 2  # 1024
    stream._remember_dims(FULL_E, WIDTH, FULL_I, 43)
    gate_blk, up_blk, down_blk = stream._gguf_layer_blocks(0)
    init_group(rank, 'tp2')

    slot13 = torch_npu.npu_format_cast(torch.empty((FULL_E, WIDTH, 2 * i_local), dtype=torch.int8, device=device), 29)
    slot2 = torch_npu.npu_format_cast(torch.empty((FULL_E, i_local, WIDTH), dtype=torch.int8, device=device), 29)

    timings_by_threads = {}
    last_weights = None
    for copy_threads in (24, 20):
        os.environ['KT_PREFILL_OPT_COPY_THREADS'] = str(copy_threads)
        opt._ensure_numa_prefetch(FULL_E, WIDTH, i_local, copy_threads=copy_threads, numa_pair=numa_pair)
        samples = []
        for step in range(9):
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            par = opt.fill_stage_numa(
                0, FULL_E, WIDTH, i_local, tp_rank=rank, tp_size=2, copy_threads=copy_threads, numa_pair=numa_pair
            )
            staged = time.perf_counter_ns()
            w13, s13, w2, s2 = opt.convert_layer_async_pinned(
                opt._numa_pf['w13'][par], opt._numa_pf['w2'][par], slot13, slot2, WIDTH, i_local, device
            )
            torch.npu.synchronize()
            end = time.perf_counter_ns()
            if step >= 2:
                samples.append(dict(stage_ms=(staged - start) / 1e6, convert_ms=(end - staged) / 1e6,
                                    total_ms=(end - start) / 1e6))
            last_weights = (w13, s13, w2, s2)
        timings_by_threads[str(copy_threads)] = samples

    w13, s13, w2, s2 = last_weights
    w13_cpu, s13_cpu, w2_cpu, s2_cpu = (t.cpu() for t in (w13, s13, w2, s2))

    # 1. Exact hashes for w13/s13
    w13_hashes = dict(w13=digest(w13_cpu), s13=digest(s13_cpu))

    # 2. Direct W2 dequant accuracy check on 16 sampled experts (verifies FRACTAL_NZ layout & scales for IN=1024)
    sample_experts = list(range(0, FULL_E, 16))
    half_nb17 = (i_local // 32) * 17
    off = rank * half_nb17
    w2_cos_list, w2_rel_list = [], []
    for e in sample_experts:
        raw_slice = down_blk[e, :, off:off + half_nb17]  # [H=4096, 544]
        ref_w2 = torch.from_numpy(dequant_mxfp4_blocks(raw_slice))  # [4096, 1024]
        # w2_cpu[e] is logical [I_local=1024, H=4096]; transpose to [H, I_local] and multiply per-H scale s2_cpu[e]
        got_w2 = w2_cpu[e].to(torch.float32).t() * s2_cpu[e].to(torch.float32).unsqueeze(-1)
        m = compare_tensors(got_w2, ref_w2)
        w2_cos_list.append(m['cosine'])
        w2_rel_list.append(m['rel_l2'])

    # 3. Distributed TP2 GMM + all_reduce on identical M=64 test inputs
    hidden, ids, weights = make_test_inputs(device)
    local_out = stream._streaming_fused_experts(hidden, w13, s13, w2, s2, weights, ids, TOP_K, FULL_E)
    dist.all_reduce(local_out)
    torch.npu.synchronize()
    if not torch.isfinite(local_out).all().item():
        raise RuntimeError(f'Non-finite TP2 GMM output on rank {rank}')
    out_cpu = local_out.cpu()
    single_gmm = torch.load(ROOT / 'single-gmm.pt', weights_only=True)
    fp32_ref = torch.load(ROOT / 'fp32-ref-gmm.pt', weights_only=True)

    save(f'tp2-rank{rank}.json', dict(
        rank=rank,
        nodes=list(opt._numa_pf['nodes']),
        experts=FULL_E,
        hidden=WIDTH,
        intermediate_local=i_local,
        packed_bytes=FULL_E * 3 * WIDTH * i_local * 17 // 32,
        timings_by_threads=timings_by_threads,
        w13_hashes=w13_hashes,
        w2_weight_check=dict(
            sampled_experts=len(sample_experts),
            min_cosine=min(w2_cos_list),
            max_rel_l2=max(w2_rel_list),
        ),
        gmm_digest=digest(out_cpu),
        tp2_vs_single=compare_tensors(out_cpu, single_gmm),
        tp2_vs_fp32=compare_tensors(out_cpu, fp32_ref),
    ))
    dist.destroy_process_group()


if __name__ == '__main__':
    phase = sys.argv[1]
    if phase == 'build':
        build_only()
    elif phase == 'single':
        run_single()
    elif phase == 'tp2':
        mp.spawn(run_tp2_worker, nprocs=2)
    else:
        raise ValueError(phase)

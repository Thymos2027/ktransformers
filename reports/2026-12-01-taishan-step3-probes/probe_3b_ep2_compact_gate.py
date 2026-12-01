"""Probe 3B Stage 0: Single-Layer EP2 Local Compact Routing Gate (M=64, 16384, 32768).

Compares on 2x Ascend 910B (E=256 -> E_local=128, I=2048):
  1. single      : Single-card full E=256 reference.
  2. ep2_masked  : Existing EP2 where out-of-shard routes map to (local_id=0, weight=0).
  3. ep2_compact : Local compact routing — filters only in-shard (token, k) pairs (~50% rows),
                   runs init_routing(top_k=1) -> gmm1 -> swiglu -> gmm2 on active rows only,
                   unpermutes + scales + index_add_ back to [M, H], then AllReduce.

Verifies numerical equivalence (r0_r1_byte_exact, rel_l2, cosine, max_abs) and measures
median gmm_ms speedup across M = 64, 16384, 32768.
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


def compact_ep2_fused_experts(
    stream_mod,
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    ep_start: int,
    ep_end: int,
    e_local: int,
) -> torch.Tensor:
    """Compact only in-shard (token, k) assignments before routing + GMM, avoiding
    wasted compute on out-of-shard zero-weight dummy routes."""
    in_shard = (topk_ids >= ep_start) & (topk_ids < ep_end)
    nz = torch.nonzero(in_shard, as_tuple=False)  # [N_active, 2]
    if nz.numel() == 0:
        return torch.zeros_like(hidden_states)

    tok_idx = nz[:, 0]
    k_idx = nz[:, 1]
    active_ids = (topk_ids[tok_idx, k_idx] - ep_start).to(torch.int32).unsqueeze(1)  # [N_active, 1]
    active_w = topk_weights[tok_idx, k_idx].to(hidden_states.dtype)  # [N_active]
    x_active = hidden_states.index_select(0, tok_idx)  # [N_active, H]

    init_routing, _ = stream_mod._routing_ops()
    permuted, expanded_row_idx, expert_tokens, pertoken_scale = (
        init_routing._init_routing(x_active, active_ids, e_local, 1)
    )
    output_dtype = torch.float16 if permuted.dtype == torch.float16 else torch.bfloat16

    permuted = torch.ops.npu.npu_grouped_matmul(
        x=[permuted],
        weight=[w13],
        scale=[w13_scale],
        per_token_scale=[pertoken_scale],
        split_item=2,
        group_list_type=stream_mod._GROUP_LIST_TYPE,
        group_type=0,
        group_list=expert_tokens,
        output_dtype=output_dtype,
    )[0]

    permuted, swiglu_scale = torch.ops.npu.npu_dequant_swiglu_quant(
        permuted, quant_mode=1, activate_left=True
    )

    permuted = torch.ops.npu.npu_grouped_matmul(
        x=[permuted],
        weight=[w2],
        scale=[w2_scale],
        per_token_scale=[swiglu_scale],
        split_item=2,
        group_list_type=stream_mod._GROUP_LIST_TYPE,
        group_type=0,
        group_list=expert_tokens,
        output_dtype=output_dtype,
    )[0]

    # With top_k=1, expanded_row_idx[i] gives the row in `permuted` corresponding to active item i.
    unpermuted = permuted.index_select(0, expanded_row_idx) * active_w.unsqueeze(1)
    out = torch.zeros_like(hidden_states)
    out.index_add_(0, tok_idx, unpermuted)
    return out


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
    dual = mode != 'single'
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
    for M in (64, 16384, 32768):
        g = torch.Generator().manual_seed(20261201 + M)
        x = (torch.randn((M, H), generator=g) * 0.02).to(dev, torch.bfloat16)
        scores = torch.randn((M, E_GLOBAL), generator=g)
        top_vals, top_idx = torch.topk(scores, 6, dim=-1)
        weights = torch.softmax(top_vals, dim=-1).to(dev, torch.bfloat16)
        ids = top_idx.to(dev, torch.int32)

        ep_start = ep_rank * e_local
        ep_end = ep_start + e_local

        def run_once():
            if mode == 'single':
                return stream._streaming_fused_experts(x, w13, s13, w2, s2, weights, ids, 6, E_GLOBAL)
            elif mode == 'ep2_masked':
                in_shard = (ids >= ep_start) & (ids < ep_end)
                l_ids = torch.where(in_shard, ids - ep_start, torch.zeros_like(ids))
                l_w = torch.where(in_shard, weights, torch.zeros_like(weights))
                out_local = stream._streaming_fused_experts(x, w13, s13, w2, s2, l_w, l_ids, 6, e_local)
                dist.all_reduce(out_local)
                return out_local
            elif mode == 'ep2_compact':
                out_local = compact_ep2_fused_experts(
                    stream, x, w13, s13, w2, s2, weights, ids, ep_start, ep_end, e_local
                )
                dist.all_reduce(out_local)
                return out_local
            else:
                raise ValueError(mode)

        # Warmup 2 + measure 5
        timings_total = []
        timings_local = []
        out = None
        for step in range(7):
            if dual:
                dist.barrier()
            torch.npu.synchronize()
            t0 = time.perf_counter_ns()
            if mode == 'ep2_compact':
                out_local = compact_ep2_fused_experts(
                    stream, x, w13, s13, w2, s2, weights, ids, ep_start, ep_end, e_local
                )
                torch.npu.synchronize()
                t_loc = time.perf_counter_ns()
                dist.all_reduce(out_local)
                out = out_local
            elif mode == 'ep2_masked':
                in_shard = (ids >= ep_start) & (ids < ep_end)
                l_ids = torch.where(in_shard, ids - ep_start, torch.zeros_like(ids))
                l_w = torch.where(in_shard, weights, torch.zeros_like(weights))
                out_local = stream._streaming_fused_experts(x, w13, s13, w2, s2, l_w, l_ids, 6, e_local)
                torch.npu.synchronize()
                t_loc = time.perf_counter_ns()
                dist.all_reduce(out_local)
                out = out_local
            else:
                out = run_once()
                torch.npu.synchronize()
                t_loc = time.perf_counter_ns()
            torch.npu.synchronize()
            t1 = time.perf_counter_ns()
            if step >= 2:
                timings_total.append((t1 - t0) / 1e6)
                timings_local.append((t_loc - t0) / 1e6)

        if not torch.isfinite(out).all().item():
            raise RuntimeError(f'Non-finite output in mode={mode} rank={rank} M={M}')
        out_cpu = out.cpu().contiguous()
        sha = hashlib.sha256(out_cpu.view(torch.uint8).numpy()).hexdigest()
        torch.save(out_cpu, ROOT / f'p3b_{mode}_r{rank}_m{M}.pt')
        cases[str(M)] = dict(
            total_ms_med=round(sorted(timings_total)[len(timings_total) // 2], 3),
            local_gmm_ms_med=round(sorted(timings_local)[len(timings_local) // 2], 3),
            allreduce_ms_med=round(
                sorted(timings_total)[len(timings_total) // 2] - sorted(timings_local)[len(timings_local) // 2], 3
            ),
            sha256=sha,
            l2=round(float(out_cpu.float().norm().item()), 6),
        )
        del x, scores, top_vals, top_idx, weights, ids, out, out_cpu
        torch.npu.empty_cache()

    rec = dict(mode=mode, rank=rank, e_local=e_local, cases=cases)
    (ROOT / f'p3b_{mode}_r{rank}.json').write_text(json.dumps(rec, indent=2) + '\n')
    print(f'[3B GATE] {mode} r{rank}: {json.dumps(rec)}', flush=True)
    if dual:
        dist.destroy_process_group()


def main():
    for m in ('ep2_masked', 'ep2_compact'):
        store = ROOT / f'hccl-3b-{m}.store'
        if store.exists():
            store.unlink()

    mp.spawn(run_worker, args=('single',), nprocs=1)
    mp.spawn(run_worker, args=('ep2_masked',), nprocs=2)
    mp.spawn(run_worker, args=('ep2_compact',), nprocs=2)

    s0 = json.loads((ROOT / 'p3b_single_r0.json').read_text())
    m0 = json.loads((ROOT / 'p3b_ep2_masked_r0.json').read_text())
    m1 = json.loads((ROOT / 'p3b_ep2_masked_r1.json').read_text())
    c0 = json.loads((ROOT / 'p3b_ep2_compact_r0.json').read_text())
    c1 = json.loads((ROOT / 'p3b_ep2_compact_r1.json').read_text())

    compare = {}
    all_ok = True
    for M in ('64', '16384', '32768'):
        t_s = torch.load(ROOT / f'p3b_single_r0_m{M}.pt').double()
        t_m = torch.load(ROOT / f'p3b_ep2_masked_r0_m{M}.pt').double()
        t_c = torch.load(ROOT / f'p3b_ep2_compact_r0_m{M}.pt').double()

        r0_r1_exact = c0['cases'][M]['sha256'] == c1['cases'][M]['sha256']

        def diff_stats(a, b):
            d = a - b
            rel = float(d.norm().item() / max(b.norm().item(), 1e-12))
            cos = float(torch.nn.functional.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0).item())
            mx = float(d.abs().max().item())
            return dict(rel_l2=round(rel, 7), cosine=round(cos, 8), max_abs=round(mx, 7))

        vs_single = diff_stats(t_c, t_s)
        vs_masked = diff_stats(t_c, t_m)
        ok = r0_r1_exact and vs_single['rel_l2'] < 0.005 and vs_masked['rel_l2'] < 0.005 and vs_single['cosine'] > 0.9999
        all_ok = all_ok and ok

        masked_ms = m0['cases'][M]['local_gmm_ms_med']
        compact_ms = c0['cases'][M]['local_gmm_ms_med']
        saved_43l_ms = round((masked_ms - compact_ms) * 43.0, 1)

        compare[M] = dict(
            r0_r1_byte_exact=r0_r1_exact,
            compact_vs_single=vs_single,
            compact_vs_masked=vs_masked,
            single_ms=s0['cases'][M]['local_gmm_ms_med'],
            masked_local_ms=masked_ms,
            compact_local_ms=compact_ms,
            masked_total_ms=m0['cases'][M]['total_ms_med'],
            compact_total_ms=c0['cases'][M]['total_ms_med'],
            local_speedup=round(masked_ms / max(compact_ms, 1e-6), 3),
            est_43l_saved_ms=saved_43l_ms,
            passed=ok,
        )

    summary = dict(
        passed=all_ok,
        single=s0,
        ep2_masked_r0=m0,
        ep2_masked_r1=m1,
        ep2_compact_r0=c0,
        ep2_compact_r1=c1,
        compare=compare,
    )
    (ROOT / 'probe3b-gate-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('[3B GATE SUMMARY]', json.dumps(summary, indent=2), flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == '__main__':
    main()

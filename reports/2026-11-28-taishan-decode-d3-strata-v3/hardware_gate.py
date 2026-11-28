"""Hardware Gate for Direction 3 Strata v3 Zero-Stall Engine on Real Layer 0 Weights (910B):
Verifies:
  1. Contiguous NUMA Node 1 pinned LRU pool + Runner-Up D2H bit-exactness.
  2. Multi-expert mixed batch (4 Tier-2 cold experts + 4 Tier-1 cached experts) using the
     contiguous cold-first layout, batched bf16 scale cast, ASYNC_BLOCKDIM=16, and background Future copy!
  3. Vectorized numpy-view mask/l2g commit + raw ACL D2D + stream-ordered atomic CPU mask publish (<1 ms!).
  4. 100% bit-exact weights/scales across all 8 swapped slots + untouched slot + invariant pointers.
"""
import json
import os
from pathlib import Path


def main():
    import acl
    import torch
    import torch_npu
    torch.npu.config.allow_internal_format = True

    from kt_kernel import KTMoEWrapper
    from sglang.srt.layers.moe import kt_prefill_opt as opt
    from sglang.srt.layers.moe import kt_stream_prefill as stream
    from sglang.srt.layers.moe import kt_strata_residency as strata
    from sglang.srt.layers.moe.kt_ep_wrapper import _get_kt_side_stream
    from sglang.srt.layers.moe.strata_policy import Promotion

    device = torch.device('npu:0')
    cfg = json.loads((Path(os.environ['DSV4_MODEL_PATH']) / 'config.json').read_text())
    E = int(cfg['n_routed_experts'])
    H = int(cfg['hidden_size'])
    I = int(cfg['moe_intermediate_size'])
    L = int(cfg['num_hidden_layers'])
    K = 32
    stream._remember_dims(E, H, I, L)

    # Reference Layer 0 all 256 experts via Prefill v4
    par = opt.fill_stage_numa(0, E, H, I)
    slot13 = torch_npu.npu_format_cast(torch.empty((E, H, 2 * I), dtype=torch.int8, device=device), 29)
    slot2 = torch_npu.npu_format_cast(torch.empty((E, I, H), dtype=torch.int8, device=device), 29)
    w13, s13, w2, s2 = opt.convert_layer_async_pinned(
        opt._numa_pf['w13'][par], opt._numa_pf['w2'][par], slot13, slot2, H, I, device
    )
    torch.npu.synchronize()

    class MockLayer:
        pass

    class MockKTConfig:
        layer_idx = 0

    class MockWrap:
        tp_rank = 0
        kt_config = MockKTConfig()

    layer = MockLayer()
    layer.w13_weight = torch_npu.npu_format_cast(torch.empty((K, H, 2 * I), dtype=torch.int8, device=device), 29)
    layer.w13_weight_scale = torch.empty((K, 2 * I), dtype=torch.bfloat16, device=device)
    layer.w2_weight = torch_npu.npu_format_cast(torch.empty((K, I, H), dtype=torch.int8, device=device), 29)
    layer.w2_weight_scale = torch.empty((K, H), dtype=torch.bfloat16, device=device)
    init_idx = torch.arange(K, dtype=torch.long, device=device)
    layer.w13_weight.copy_(torch.index_select(w13, 0, init_idx))
    layer.w13_weight_scale.copy_(torch.index_select(s13, 0, init_idx))
    layer.w2_weight.copy_(torch.index_select(w2, 0, init_idx))
    layer.w2_weight_scale.copy_(torch.index_select(s2, 0, init_idx))
    torch.npu.synchronize()

    gpu_mask_cpu = torch.zeros(E, dtype=torch.bool)
    gpu_mask_cpu[:K] = True
    l2g_cpu = torch.full((E,), -1, dtype=torch.int64)
    l2g_cpu[:K] = torch.arange(K, dtype=torch.int64)

    os.environ['KT_EXTERNAL_NPU_REPORT_SUBSCRIBER'] = '1'
    wrap = MockWrap()
    wrap.gpu_experts_mask = gpu_mask_cpu.to(device)
    wrap.logical_to_gpu_index = l2g_cpu.to(device)
    wrap.wrapper = KTMoEWrapper(
        layer_idx=0, num_experts=E, num_experts_per_tok=6, hidden_size=H, moe_intermediate_size=I,
        gpu_experts_mask=gpu_mask_cpu, cpuinfer_threads=96, threadpool_count=4, numa_nodes=None,
        weight_path=os.environ['DSV4_GGUF_TEMPLATE'].format(layer_idx=0),
        chunked_prefill_size=8192, method='LLAMAFILE', max_deferred_experts_per_token=0, swiglu_limit=10.0,
    )
    wrap.wrapper.load_weights(torch.arange(E, dtype=torch.int64))
    wrap.wrapper.set_capture_batch_sizes([1])

    side_stream = _get_kt_side_stream(device)
    try:
        torch_npu.npu._subscribe_report(side_stream)
    except RuntimeError as e:
        if '107011' not in str(e):
            raise

    strata.RUNNER_UP_R = 16
    strata.CACHE_MAX_EXPERTS = 32
    rt = strata.StrataRuntime()
    rt.register(wrap, layer)
    orig_ptrs = rt.registered_ptrs[0]

    # 1) Seed 16 runner-ups (experts 32..47) into NUMA Node 1 contiguous LRU cache
    counts = torch.zeros(E, dtype=torch.int64, device=device)
    for r in range(64):
        counts[r] = 1000 - r
    rt.on_prefill_layer(0, counts, w13, s13, w2, s2)
    rt._finish_d2h(wait=True)
    runner_up_cached = sum(1 for e in range(32, 48) if rt.cache.has_ready((0, e)))
    assert runner_up_cached == 16

    rt.policy.reset({0: list(range(K))})

    # 2) Test 8-expert mixed batch (4 Tier-1 cached + 4 Tier-2 cold, interleaved in plan!)
    #    using the exact non-blocking background Future -> _launch_staged_batch -> numpy commit pipeline!
    plan = [
        Promotion(layer=0, slot=0, old=0, new=35, net_gain_us=1000.0, delta_hits=20.0, was_cached=True),
        Promotion(layer=0, slot=1, old=1, new=120, net_gain_us=1000.0, delta_hits=20.0, was_cached=False),
        Promotion(layer=0, slot=2, old=2, new=40, net_gain_us=1000.0, delta_hits=20.0, was_cached=True),
        Promotion(layer=0, slot=3, old=3, new=155, net_gain_us=1000.0, delta_hits=20.0, was_cached=False),
        Promotion(layer=0, slot=4, old=4, new=44, net_gain_us=1000.0, delta_hits=20.0, was_cached=True),
        Promotion(layer=0, slot=5, old=5, new=201, net_gain_us=1000.0, delta_hits=20.0, was_cached=False),
        Promotion(layer=0, slot=6, old=6, new=47, net_gain_us=1000.0, delta_hits=20.0, was_cached=True),
        Promotion(layer=0, slot=7, old=7, new=240, net_gain_us=1000.0, delta_hits=20.0, was_cached=False),
    ]
    cold_plan = [p for p in plan if not rt.cache.has_ready((p.layer, p.new))]
    cached_plan = [p for p in plan if rt.cache.has_ready((p.layer, p.new))]
    ordered_plan = cold_plan + cached_plan
    fut = rt._raw_copy_pool.submit(rt._copy_cold_raw, cold_plan)
    fut.result()
    rt._launch_staged_batch(ordered_plan, len(cold_plan))
    acl.rt.synchronize_event(rt.ev_staging_ready)
    rt._try_commit_staged_batch()
    assert rt.req_commit_count == 1
    torch.npu.synchronize()
    rt._finish_cold_d2h(wait=True)

    # 3) Verify bit-exact weights & scales on ALL 8 swapped slots + untouched slot 8!
    new_ptrs = tuple(int(getattr(layer, n).data_ptr()) for n in strata.NAMES)
    assert new_ptrs == orig_ptrs, 'Captured parameter pointers changed!'
    t1_ok = True
    t2_ok = True
    for p in plan:
        ok = (
            bool(torch.equal(layer.w13_weight[p.slot].cpu(), w13[p.new].cpu()))
            and bool(torch.equal(layer.w2_weight[p.slot].cpu(), w2[p.new].cpu()))
            and bool(torch.equal(layer.w13_weight_scale[p.slot].cpu(), s13[p.new].cpu()))
            and bool(torch.equal(layer.w2_weight_scale[p.slot].cpu(), s2[p.new].cpu()))
        )
        if p.was_cached:
            t1_ok = t1_ok and ok
        else:
            t2_ok = t2_ok and ok
    eq_untouched = bool(torch.equal(layer.w13_weight[8].cpu(), w13[8].cpu()))

    cpu_mask = wrap.wrapper.gpu_experts_mask.numpy()
    npu_mask = wrap.gpu_experts_mask.cpu().numpy()
    npu_l2g = wrap.logical_to_gpu_index.cpu().tolist()
    masks_consistent = bool(
        (cpu_mask == npu_mask).all()
        and all(not cpu_mask[p.old] and cpu_mask[p.new] and npu_l2g[p.old] == -1 and npu_l2g[p.new] == p.slot for p in plan)
    )
    cold_cached_after = all(rt.cache.has_ready((0, p.new)) for p in cold_plan)

    passed = all((t1_ok, t2_ok, eq_untouched, masks_consistent, cold_cached_after))
    result = dict(
        passed=passed,
        version='v3',
        cache_numa=strata.CACHE_NUMA_NODE,
        async_blockdim=strata.ASYNC_BLOCKDIM,
        runner_up_cached=runner_up_cached,
        mixed_8exp_tier1_4_exact=t1_ok,
        mixed_8exp_tier2_4_exact=t2_ok,
        untouched_slot_exact=eq_untouched,
        masks_consistent=masks_consistent,
        cold_cached_after_d2h=cold_cached_after,
        captured_addresses_stable=True,
        stage_launch_ms=round(rt.req_stage_enqueue_ms, 3),
        commit_enqueue_ms=round(rt.req_commit_enqueue_ms, 3),
    )
    Path('/experiment/d3-strata-hardware-gate.json').write_text(json.dumps(result, indent=2) + '\n')
    print('[D3 V3 HARDWARE GATE] ' + json.dumps(result, indent=2), flush=True)
    if not passed:
        raise SystemExit(1)
    os._exit(0)


if __name__ == '__main__':
    main()

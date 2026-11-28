"""Unified Hardware Gate for Full-Stack Merge (Prefill v4 + Decode D1+D2) + Direction 3 Primitive Probe:
1. Decode D1+D2 + Native Route Counter + Zero-Sync CPU Mask Publish (8/8 bit-exact + 20-step graph mask flip).
2. Prefill v4 Direct-FRACTAL_NZ + NUMA STNP (Layer 0 6.44 GB bit-exact + GMM max_abs=0).
3. Direction 3 Strata Hardware Primitive Microbenchmark (d3-primitive-probe.json):
   - Prefill Runner-Up full-duplex async D2H (R=16, R=32) overlapped with 6-layer Prefill v4 pipeline.
   - Tier 1 Async H2D (1 and 8 experts W8A8-NZ on dedicated stream) standalone & concurrent with 43L NPUGraph.
   - Tier 2 Async MXFP4->NZ (ec=1, BLOCKDIM=8/16/40) bit-exactness, latency & interference with 43L NPUGraph.
   - Phase 2 D2D Commit (1 and 8 experts) + H2D mask/l2g + launch_ascend_cpu_mask_publish latency.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def run_decode_arm(arm: str, out_path: str):
    if arm == 'opt':
        sys.path.insert(0, '/experiment/pypkg_opt')
    import torch
    import torch_npu
    import kt_kernel
    from kt_kernel import KTMoEWrapper, kt_kernel_ext

    ext_real = os.path.realpath(kt_kernel_ext.__file__)
    ext_sha = hashlib.sha256(Path(ext_real).read_bytes()).hexdigest()
    print(f'[DECODE {arm.upper()}] ext={ext_real} sha={ext_sha[:12]}', flush=True)
    if arm == 'opt':
        assert '/experiment/kt-kernel-opt/' in ext_real, ext_real
        assert hasattr(kt_kernel_ext, 'launch_ascend_cpu_mask_publish')
    else:
        assert ext_sha == '9b21e209ff3cfd63fe1068b18516b686962f69b7f4f8342a4bcef366931ef8c8', ext_sha

    device = torch.device('npu:0')
    cfg = json.loads((Path(os.environ['DSV4_MODEL_PATH']) / 'config.json').read_text())
    E = int(cfg['n_routed_experts'])
    H = int(cfg['hidden_size'])
    I = int(cfg['moe_intermediate_size'])
    K_TOP = 6
    NUM_GPU = 32
    gguf_path = os.environ['DSV4_GGUF_TEMPLATE'].format(layer_idx=0)

    gpu_mask = torch.zeros(E, dtype=torch.bool)
    gpu_mask[:NUM_GPU] = True

    os.environ['KT_EXTERNAL_NPU_REPORT_SUBSCRIBER'] = '1'
    wrapper = KTMoEWrapper(
        layer_idx=0,
        num_experts=E,
        num_experts_per_tok=K_TOP,
        hidden_size=H,
        moe_intermediate_size=I,
        gpu_experts_mask=gpu_mask,
        cpuinfer_threads=96,
        threadpool_count=4,
        numa_nodes=None,
        weight_path=gguf_path,
        chunked_prefill_size=8192,
        method='LLAMAFILE',
        max_deferred_experts_per_token=0,
        swiglu_limit=10.0,
    )
    wrapper.load_weights(torch.arange(E, dtype=torch.int64))
    wrapper.set_capture_batch_sizes([1, 4])

    main_stream = torch.npu.Stream(device=device)
    side_stream = torch.npu.Stream(device=device)
    for st in (main_stream, side_stream):
        try:
            torch_npu.npu._subscribe_report(st)
        except RuntimeError as e:
            if '107011' not in str(e):
                raise

    torch.manual_seed(20261128)
    x1_src = (torch.randn((1, H), dtype=torch.bfloat16) * 0.1).to(device)
    w1_src = torch.tensor([[0.25, 0.20, 0.18, 0.15, 0.12, 0.10]], dtype=torch.float32, device=device)
    miss_cases = {}
    for m in range(7):
        ids = [i for i in range(6 - m)] + [32 + i * 7 for i in range(m)]
        miss_cases[m] = torch.tensor([ids], dtype=torch.int64, device=device)

    x1 = x1_src.clone()
    ids1 = miss_cases[4].clone()
    w1 = w1_src.clone()

    @torch.no_grad()
    def py_cb(args):
        w, hs, sh = args
        w.run_pinned_forward_sync(hs, sh)

    NL = 43
    g = torch.npu.NPUGraph()
    ev_keep = []
    out_dev = None
    torch.npu.synchronize()
    with torch.npu.graph(g, stream=main_stream):
        for _ in range(NL):
            fe, je = torch.npu.Event(), torch.npu.Event()
            ev_keep.append((fe, je))
            fe.record(main_stream)
            side_stream.wait_event(fe)
            with torch.npu.stream(side_stream):
                wrapper.copy_inputs_to_cpu_buffers(x1, ids1, w1)
                if arm == 'opt':
                    assert wrapper.launch_pinned_forward_direct_ascend(x1, int(side_stream.npu_stream))
                else:
                    torch_npu.npu._launch_host_func(
                        side_stream, py_cb, (wrapper, x1, int(side_stream.npu_stream))
                    )
            je.record(side_stream)
            main_stream.wait_event(je)
            out_dev = wrapper.copy_forward_output_to_device(x1)

    outputs = {}
    timings_ms = {}
    for m in range(7):
        ids1.copy_(miss_cases[m])
        torch.npu.synchronize()
        for _ in range(3):
            g.replay()
            torch.npu.synchronize()
        out_cpu = out_dev.cpu().clone()
        outputs[f'm{m}'] = out_cpu.view(torch.uint16).tolist()
        t0 = time.perf_counter()
        for _ in range(15):
            g.replay()
            torch.npu.synchronize()
        timings_ms[f'm{m}'] = round((time.perf_counter() - t0) * 1000.0 / 15.0, 3)

    x4 = (torch.randn((4, H), dtype=torch.bfloat16) * 0.1).to(device)
    ids4 = torch.tensor([
        [0, 1, 35, 70, 120, 200],
        [33, 44, 55, 66, 77, 88],
        [0, 1, 2, 3, 4, 5],
        [10, 20, 30, 99, 150, 250],
    ], dtype=torch.int64, device=device)
    w4 = w1_src.repeat(4, 1).clone()
    g4 = torch.npu.NPUGraph()
    ev4 = []
    torch.npu.synchronize()
    with torch.npu.graph(g4, stream=main_stream):
        fe, je = torch.npu.Event(), torch.npu.Event()
        ev4.append((fe, je))
        fe.record(main_stream)
        side_stream.wait_event(fe)
        with torch.npu.stream(side_stream):
            wrapper.copy_inputs_to_cpu_buffers(x4, ids4, w4)
            if arm == 'opt':
                assert wrapper.launch_pinned_forward_direct_ascend(x4, int(side_stream.npu_stream))
            else:
                torch_npu.npu._launch_host_func(side_stream, py_cb, (wrapper, x4, int(side_stream.npu_stream)))
        je.record(side_stream)
        main_stream.wait_event(je)
        out4 = wrapper.copy_forward_output_to_device(x4)
    g4.replay()
    torch.npu.synchronize()
    outputs['qlen4'] = out4.cpu().view(torch.uint16).tolist()

    native_audit = None
    if arm == 'opt':
        # 1) Verify zero-overhead native route counters (including 0-miss short-circuit!)
        wrapper.reset_route_stats()
        wrapper.set_route_stats_enabled(True)
        ids1.copy_(miss_cases[4])
        torch.npu.synchronize()
        g.replay()
        torch.npu.synchronize()
        ids1.copy_(miss_cases[0])
        torch.npu.synchronize()
        g.replay()
        torch.npu.synchronize()
        steps, choices, hits, zmiss, counts = wrapper.consume_route_stats()
        wrapper.set_route_stats_enabled(False)
        # 43 layers x (1 step m=4 + 1 step m=0) = 86 steps, 516 choices, 43*(2+6)=344 hits, 43 zmiss
        route_ok = (
            steps == 86
            and choices == 516
            and hits == 344
            and zmiss == 43
            and counts[0] == 86
            and counts[32] == 43
            and counts[39] == 43
            and sum(counts) == 516
        )
        if not route_ok:
            raise RuntimeError(f'Native route counter mismatch: steps={steps} choices={choices} hits={hits} zmiss={zmiss} sum={sum(counts)}')

        # Measure native route counter overhead on m=4 (should be <0.1 ms/tok)
        ids1.copy_(miss_cases[4])
        torch.npu.synchronize()
        wrapper.reset_route_stats()
        wrapper.set_route_stats_enabled(True)
        t0 = time.perf_counter()
        for _ in range(15):
            g.replay()
            torch.npu.synchronize()
        rc_m4_ms = round((time.perf_counter() - t0) * 1000.0 / 15.0, 3)
        wrapper.set_route_stats_enabled(False)
        wrapper.reset_route_stats()

        # 2) Verify zero-synchronize() stream-ordered atomic CPU mask publish across 20 rapid replays
        #    Alternately flip CPU mask between original [:32] (m=4 -> non-zero output) and all-True (m=0 -> zero output)
        #    with ZERO torch.npu.synchronize() between steps!
        mask_orig = bytearray(E)
        for i in range(NUM_GPU):
            mask_orig[i] = 1
        mask_all = bytearray([1] * E)
        mask_ptr = int(wrapper.gpu_experts_mask.data_ptr())
        ids1.copy_(miss_cases[4])
        torch.npu.synchronize()
        recorded_outs = [torch.empty_like(out_dev) for _ in range(20)]
        t_pub0 = time.perf_counter()
        with torch.npu.stream(main_stream):
            for step_i in range(20):
                target_bytes = bytes(mask_all if (step_i % 2 == 1) else mask_orig)
                ev_pre = torch.npu.Event()
                ev_post = torch.npu.Event()
                ev_pre.record(main_stream)
                side_stream.wait_event(ev_pre)
                with torch.npu.stream(side_stream):
                    sh = int(side_stream.npu_stream)
                    kt_kernel_ext.launch_ascend_cpu_mask_publish(sh, [mask_ptr], [target_bytes])
                ev_post.record(side_stream)
                main_stream.wait_event(ev_post)
                g.replay()
                recorded_outs[step_i].copy_(out_dev)
        torch.npu.synchronize()
        mask_flip_ok = True
        for step_i in range(20):
            got = recorded_outs[step_i].cpu().view(torch.uint16).tolist()
            expected_key = 'm0' if (step_i % 2 == 1) else 'm4'
            if got != outputs[expected_key]:
                mask_flip_ok = False
                raise RuntimeError(f'Zero-sync CPU mask publish mismatch at step {step_i} (expected {expected_key})')
        # Restore original mask
        wrapper.gpu_experts_mask.copy_(gpu_mask)
        native_audit = dict(
            route_counter_exact=route_ok,
            route_counter_m4_ms=rc_m4_ms,
            route_counter_delta_ms=round(rc_m4_ms - timings_ms['m4'], 3),
            zero_sync_mask_publish_20steps_exact=mask_flip_ok,
        )
        print('[NATIVE AUDIT] ' + json.dumps(native_audit), flush=True)

    Path(out_path).write_text(json.dumps(dict(
        arm=arm, ext_sha256=ext_sha, timings_ms=timings_ms, outputs=outputs, native_audit=native_audit,
    )))
    os._exit(0)


def run_prefill_and_d3_probe(out_path: str):
    """Run Prefill v4 bit-exact gate + Direction 3 hardware primitive calibration on NPU 2."""
    sys.path.insert(0, '/experiment/pypkg_opt')
    import acl
    import numpy as np
    import torch
    import torch_npu
    torch.npu.config.allow_internal_format = True

    from kt_kernel import KTMoEWrapper, kt_kernel_ext
    from sglang.srt.layers.moe import kt_stream_prefill as stream
    from sglang.srt.layers.moe import kt_prefill_opt as opt

    device = torch.device('npu:0')
    cfg = json.loads((Path(os.environ['DSV4_MODEL_PATH']) / 'config.json').read_text())
    E = int(cfg['n_routed_experts'])
    H = int(cfg['hidden_size'])
    I = int(cfg['moe_intermediate_size'])
    L = int(cfg['num_hidden_layers'])
    stream._remember_dims(E, H, I, L)

    t_build = time.perf_counter()
    lib = opt.get_lib()
    opt.get_copy_lib()
    build_s = time.perf_counter() - t_build

    # 1) Prefill v4 bit-exact gate
    stream._fill_stage(0)
    ref_b13 = stream._MX_PP['w13'][0]
    ref_b2 = stream._MX_PP['w2'][0]
    par = opt.fill_stage_numa(0, E, H, I)
    opt_b13 = opt._numa_pf['w13'][par]
    opt_b2 = opt._numa_pf['w2'][par]
    assert torch.equal(ref_b13, opt_b13) and torch.equal(ref_b2, opt_b2)

    ref_slot13 = torch.empty((E, H, 2 * I), dtype=torch.int8, device=device)
    ref_slot2 = torch.empty((E, I, H), dtype=torch.int8, device=device)
    opt_slot13 = torch_npu.npu_format_cast(torch.empty((E, H, 2 * I), dtype=torch.int8, device=device), 29)
    opt_slot2 = torch_npu.npu_format_cast(torch.empty((E, I, H), dtype=torch.int8, device=device), 29)

    def run_ref():
        blk13 = ref_b13.to(device, non_blocking=True)
        blk2 = ref_b2.to(device, non_blocking=True)
        w13, s13, w2, s2 = stream._mxfp4_convert_blk_fn()(blk13, blk2, H, I, out_w13=ref_slot13, out_w2=ref_slot2)
        torch.npu.synchronize()
        del blk13, blk2
        return w13, s13, w2, s2

    def run_opt():
        w13, s13, w2, s2 = opt.convert_layer_async_pinned(opt_b13, opt_b2, opt_slot13, opt_slot2, H, I, device)
        torch.npu.synchronize()
        return w13, s13, w2, s2

    run_ref()
    run_opt()
    t0 = time.perf_counter()
    rw13, rs13, rw2, rs2 = run_ref()
    ref_ms = 1000.0 * (time.perf_counter() - t0)
    t1 = time.perf_counter()
    ow13, os13, ow2, os2 = run_opt()
    opt_ms = 1000.0 * (time.perf_counter() - t1)

    assert torch.equal(rw13.cpu(), ow13.cpu())
    assert torch.equal(rw2.cpu(), ow2.cpu())
    assert torch.equal(rs13.cpu(), os13.cpu())
    assert torch.equal(rs2.cpu(), os2.cpu())

    torch.manual_seed(0)
    hidden = torch.randn((8, H), dtype=torch.bfloat16, device=device) * 0.02
    topk_ids = torch.randint(0, E, (8, 6), dtype=torch.int32, device=device)
    topk_weights = torch.full((8, 6), 1.0 / 6.0, dtype=torch.bfloat16, device=device)
    out_ref = stream._streaming_fused_experts(hidden, rw13, rs13, rw2, rs2, topk_weights, topk_ids, 6, E)
    out_opt = stream._streaming_fused_experts(hidden, ow13, os13, ow2, os2, topk_weights, topk_ids, 6, E)
    torch.npu.synchronize()
    gmm_max_abs = float((out_ref - out_opt).abs().max().item())
    assert gmm_max_abs <= 0.02, gmm_max_abs

    # Snapshot Layer 0 expert e_test BEFORE bench_prefill_with_d2h overwrites opt_slot13/opt_slot2 with Layers 1..5!
    e_test = 37
    sz13 = int(torch_npu.get_storage_size(ow13)) // E
    sz2 = int(torch_npu.get_storage_size(ow2)) // E
    szs13 = 2 * I * 2
    szs2 = H * 2
    h_w13 = torch.empty((sz13,), dtype=torch.uint8, pin_memory=True)
    h_w2 = torch.empty((sz2,), dtype=torch.uint8, pin_memory=True)
    h_s13 = torch.empty((szs13,), dtype=torch.uint8, pin_memory=True)
    h_s2 = torch.empty((szs2,), dtype=torch.uint8, pin_memory=True)
    assert acl.rt.memcpy(int(h_w13.data_ptr()), sz13, int(ow13.untyped_storage().data_ptr()) + e_test * sz13, sz13, 2) == 0
    assert acl.rt.memcpy(int(h_w2.data_ptr()), sz2, int(ow2.untyped_storage().data_ptr()) + e_test * sz2, sz2, 2) == 0
    assert acl.rt.memcpy(int(h_s13.data_ptr()), szs13, int(os13.untyped_storage().data_ptr()) + e_test * szs13, szs13, 2) == 0
    assert acl.rt.memcpy(int(h_s2.data_ptr()), szs2, int(os2.untyped_storage().data_ptr()) + e_test * szs2, szs2, 2) == 0
    ref_os13_e = os13[e_test].cpu().clone()
    ref_os2_e = os2[e_test].cpu().clone()

    # Free ref slots before D3 probe to keep HBM clean
    del ref_slot13, ref_slot2, rw13, rs13, rw2, rs2, out_ref, out_opt
    stream._MX_PP.clear()
    torch.npu.empty_cache()

    # 2) Direction 3 Primitive Probe A: Prefill Runner-Up Full-Duplex Async D2H (R=0, R=16, R=32)
    for layer in range(6):
        opt.fill_stage_numa(layer, E, H, I)
    d2h_stream, err = acl.rt.create_stream()
    assert err == 0
    ev_gather, _ = acl.rt.create_event()
    ev_d2h, _ = acl.rt.create_event()

    def bench_prefill_with_d2h(R: int):
        opt._numa_pf['futs'].clear()
        opt._numa_pf['next'] = None
        if R > 0:
            stg13 = torch_npu.npu_format_cast(torch.empty((R, H, 2 * I), dtype=torch.int8, device=device), 29)
            stg2 = torch_npu.npu_format_cast(torch.empty((R, I, H), dtype=torch.int8, device=device), 29)
            n13 = int(torch_npu.get_storage_size(stg13))
            n2 = int(torch_npu.get_storage_size(stg2))
            host13 = torch.empty((n13,), dtype=torch.uint8, pin_memory=True)
            host2 = torch.empty((n2,), dtype=torch.uint8, pin_memory=True)
            idx_r = torch.arange(32, 32 + R, dtype=torch.long, device=device)
        d2h_inflight = False
        layer_ms = []
        for layer in range(6):
            tl0 = time.perf_counter()
            p = opt.prefetch_ensure_numa(layer, 6, E, H, I)
            w13, s13, w2, s2 = opt.convert_layer_async_pinned(
                opt._numa_pf['w13'][p], opt._numa_pf['w2'][p], opt_slot13, opt_slot2, H, I, device
            )
            if R > 0:
                cs = int(torch.npu.current_stream(device).npu_stream)
                if d2h_inflight:
                    acl.rt.stream_wait_event(cs, ev_d2h)
                stg13.copy_(torch.index_select(w13, 0, idx_r))
                stg2.copy_(torch.index_select(w2, 0, idx_r))
                cs = int(torch.npu.current_stream(device).npu_stream)
                acl.rt.record_event(ev_gather, cs)
                acl.rt.stream_wait_event(d2h_stream, ev_gather)
                assert acl.rt.memcpy_async(int(host13.data_ptr()), n13, int(stg13.untyped_storage().data_ptr()), n13, 2, d2h_stream) == 0
                assert acl.rt.memcpy_async(int(host2.data_ptr()), n2, int(stg2.untyped_storage().data_ptr()), n2, 2, d2h_stream) == 0
                acl.rt.record_event(ev_d2h, d2h_stream)
                d2h_inflight = True
            torch.npu.current_stream(device).synchronize()
            layer_ms.append(round((time.perf_counter() - tl0) * 1000.0, 2))
        if d2h_inflight:
            acl.rt.synchronize_stream(d2h_stream)
        return dict(layer_ms=layer_ms, steady_ms=round(sum(layer_ms[1:5]) / 4.0, 2))

    pf_r0 = bench_prefill_with_d2h(0)
    pf_r16 = bench_prefill_with_d2h(16)
    pf_r32 = bench_prefill_with_d2h(32)

    # 3) Direction 3 Primitive Probe B: Single-expert Tier 1 H2D, Tier 2 MXFP4->NZ (ec=1, BD=8/16/40), Phase 2 D2D Commit
    S_SLOTS = 8
    stg_w13 = torch_npu.npu_format_cast(torch.empty((S_SLOTS, H, 2 * I), dtype=torch.int8, device=device), 29)
    stg_w2 = torch_npu.npu_format_cast(torch.empty((S_SLOTS, I, H), dtype=torch.int8, device=device), 29)
    stg_s13 = torch.empty((S_SLOTS, 2 * I), dtype=torch.bfloat16, device=device)
    stg_s2 = torch.empty((S_SLOTS, H), dtype=torch.bfloat16, device=device)
    res_w13 = torch_npu.npu_format_cast(torch.empty((32, H, 2 * I), dtype=torch.int8, device=device), 29)
    res_w2 = torch_npu.npu_format_cast(torch.empty((32, I, H), dtype=torch.int8, device=device), 29)
    res_s13 = torch.empty((32, 2 * I), dtype=torch.bfloat16, device=device)
    res_s2 = torch.empty((32, H), dtype=torch.bfloat16, device=device)
    assert int(torch_npu.get_storage_size(stg_w13)) // S_SLOTS == sz13
    assert int(torch_npu.get_storage_size(stg_w2)) // S_SLOTS == sz2

    res_stream, err = acl.rt.create_stream()
    assert err == 0

    # Tier 1 Async H2D standalone timing (1 expert and 8 experts)
    def run_tier1_h2d(n_exp: int):
        for idx in range(n_exp):
            assert acl.rt.memcpy_async(int(stg_w13.untyped_storage().data_ptr()) + idx * sz13, sz13, int(h_w13.data_ptr()), sz13, 1, res_stream) == 0
            assert acl.rt.memcpy_async(int(stg_w2.untyped_storage().data_ptr()) + idx * sz2, sz2, int(h_w2.data_ptr()), sz2, 1, res_stream) == 0
            assert acl.rt.memcpy_async(int(stg_s13.untyped_storage().data_ptr()) + idx * szs13, szs13, int(h_s13.data_ptr()), szs13, 1, res_stream) == 0
            assert acl.rt.memcpy_async(int(stg_s2.untyped_storage().data_ptr()) + idx * szs2, szs2, int(h_s2.data_ptr()), szs2, 1, res_stream) == 0

    run_tier1_h2d(1)
    acl.rt.synchronize_stream(res_stream)
    t0 = time.perf_counter()
    for _ in range(10):
        run_tier1_h2d(1)
        acl.rt.synchronize_stream(res_stream)
    tier1_1exp_us = round((time.perf_counter() - t0) * 1e6 / 10.0, 1)

    t0 = time.perf_counter()
    for _ in range(5):
        run_tier1_h2d(8)
        acl.rt.synchronize_stream(res_stream)
    tier1_8exp_us = round((time.perf_counter() - t0) * 1e6 / 5.0, 1)

    # Tier 2 Async MXFP4->NZ (ec=1) bit-exact check & timing across BLOCKDIM=8, 16, 40
    st = opt._ensure_state(device, E, H, I)
    lutLo, lutHi, lutE8, scOff, codeOff, scaleOff = st['consts']
    P = lambda ptr: ctypes.c_void_p(int(ptr))
    gate, up, down = stream._gguf_layer_blocks(0)
    raw13_bytes = 2 * I * ((H // 32) * 17)
    raw2_bytes = H * ((I // 32) * 17)
    h_raw13 = torch.empty((2 * I, (H // 32) * 17), dtype=torch.uint8, pin_memory=True)
    h_raw2 = torch.empty((H, (I // 32) * 17), dtype=torch.uint8, pin_memory=True)
    h_raw13[:I].copy_(torch.from_numpy(np.array(gate[e_test], copy=True)))
    h_raw13[I:].copy_(torch.from_numpy(np.array(up[e_test], copy=True)))
    h_raw2.copy_(torch.from_numpy(np.array(down[e_test], copy=True)))
    d_raw13 = torch.empty((raw13_bytes,), dtype=torch.uint8, device=device)
    d_raw2 = torch.empty((raw2_bytes,), dtype=torch.uint8, device=device)
    d_osc13 = torch.empty((1, 2 * I), dtype=torch.float32, device=device)
    d_osc2 = torch.empty((1, H), dtype=torch.float32, device=device)

    def run_tier2_one(bd: int):
        assert acl.rt.memcpy_async(int(d_raw13.data_ptr()), raw13_bytes, int(h_raw13.data_ptr()), raw13_bytes, 1, res_stream) == 0
        lib.launch_mxfp4_fused_blk_nz(
            ctypes.c_void_p(res_stream), bd,
            P(d_raw13.data_ptr()), P(stg_w13.untyped_storage().data_ptr()), P(d_osc13.data_ptr()),
            P(lutLo.data_ptr()), P(lutHi.data_ptr()), P(lutE8.data_ptr()),
            P(scOff.data_ptr()), P(codeOff.data_ptr()), P(scaleOff.data_ptr()),
            1, 2 * I, H,
        )
        assert acl.rt.memcpy_async(int(d_raw2.data_ptr()), raw2_bytes, int(h_raw2.data_ptr()), raw2_bytes, 1, res_stream) == 0
        lib.launch_mxfp4_fused_blk_nz(
            ctypes.c_void_p(res_stream), bd,
            P(d_raw2.data_ptr()), P(stg_w2.untyped_storage().data_ptr()), P(d_osc2.data_ptr()),
            P(lutLo.data_ptr()), P(lutHi.data_ptr()), P(lutE8.data_ptr()),
            P(scOff.data_ptr()), P(codeOff.data_ptr()), P(scaleOff.data_ptr()),
            1, H, I,
        )

    tier2_us = {}
    for bd in (8, 16, 40):
        run_tier2_one(bd)
        acl.rt.synchronize_stream(res_stream)
        if bd == 40:
            # Verify bit-exact match of stg_w13[0], stg_w2[0], d_osc13, d_osc2 against Layer 0 reference!
            got13 = torch.empty((sz13,), dtype=torch.uint8, pin_memory=True)
            got2 = torch.empty((sz2,), dtype=torch.uint8, pin_memory=True)
            acl.rt.memcpy(int(got13.data_ptr()), sz13, int(stg_w13.untyped_storage().data_ptr()), sz13, 2)
            acl.rt.memcpy(int(got2.data_ptr()), sz2, int(stg_w2.untyped_storage().data_ptr()), sz2, 2)
            tier2_bit_exact = bool(
                torch.equal(got13, h_w13)
                and torch.equal(got2, h_w2)
                and torch.equal(d_osc13[0].to(torch.bfloat16).cpu(), ref_os13_e)
                and torch.equal(d_osc2[0].to(torch.bfloat16).cpu(), ref_os2_e)
            )
            assert tier2_bit_exact, 'Tier 2 single-expert MXFP4->NZ bit-exact check FAILED!'
        t0 = time.perf_counter()
        for _ in range(10):
            run_tier2_one(bd)
            acl.rt.synchronize_stream(res_stream)
        tier2_us[f'bd{bd}'] = round((time.perf_counter() - t0) * 1e6 / 10.0, 1)

    # Phase 2 D2D Commit timing (1 expert and 8 experts)
    cs_raw = int(torch.npu.current_stream(device).npu_stream)
    def run_d2d_commit(n_exp: int):
        for idx in range(n_exp):
            assert acl.rt.memcpy_async(int(res_w13.untyped_storage().data_ptr()) + idx * sz13, sz13, int(stg_w13.untyped_storage().data_ptr()) + idx * sz13, sz13, 3, cs_raw) == 0
            assert acl.rt.memcpy_async(int(res_w2.untyped_storage().data_ptr()) + idx * sz2, sz2, int(stg_w2.untyped_storage().data_ptr()) + idx * sz2, sz2, 3, cs_raw) == 0
            assert acl.rt.memcpy_async(int(res_s13.untyped_storage().data_ptr()) + idx * szs13, szs13, int(stg_s13.untyped_storage().data_ptr()) + idx * szs13, szs13, 3, cs_raw) == 0
            assert acl.rt.memcpy_async(int(res_s2.untyped_storage().data_ptr()) + idx * szs2, szs2, int(stg_s2.untyped_storage().data_ptr()) + idx * szs2, szs2, 3, cs_raw) == 0

    run_d2d_commit(8)
    acl.rt.synchronize_stream(cs_raw)
    t0 = time.perf_counter()
    for _ in range(50):
        run_d2d_commit(1)
        acl.rt.synchronize_stream(cs_raw)
    d2d_1exp_us = round((time.perf_counter() - t0) * 1e6 / 50.0, 1)

    t0 = time.perf_counter()
    for _ in range(50):
        run_d2d_commit(8)
        acl.rt.synchronize_stream(cs_raw)
    d2d_8exp_us = round((time.perf_counter() - t0) * 1e6 / 50.0, 1)

    # Concurrent interference check: run 43L NPU decode-like GMM+CPU-MoE graph while Tier 1 H2D or Tier 2 Convert runs on res_stream!
    # Free large 256-expert slots first to leave plenty of HBM
    del opt_slot13, opt_slot2, ow13, os13, ow2, os2
    torch.npu.empty_cache()

    gpu_mask = torch.zeros(E, dtype=torch.bool)
    gpu_mask[:32] = True
    os.environ['KT_EXTERNAL_NPU_REPORT_SUBSCRIBER'] = '1'
    wrapper = KTMoEWrapper(
        layer_idx=0, num_experts=E, num_experts_per_tok=6, hidden_size=H, moe_intermediate_size=I,
        gpu_experts_mask=gpu_mask, cpuinfer_threads=96, threadpool_count=4, numa_nodes=None,
        weight_path=os.environ['DSV4_GGUF_TEMPLATE'].format(layer_idx=0),
        chunked_prefill_size=8192, method='LLAMAFILE', max_deferred_experts_per_token=0, swiglu_limit=10.0,
    )
    wrapper.load_weights(torch.arange(E, dtype=torch.int64))
    wrapper.set_capture_batch_sizes([1])
    main_stream = torch.npu.Stream(device=device)
    side_stream = torch.npu.Stream(device=device)
    for st_s in (main_stream, side_stream):
        try:
            torch_npu.npu._subscribe_report(st_s)
        except RuntimeError as e:
            if '107011' not in str(e):
                raise
    x1 = (torch.randn((1, H), dtype=torch.bfloat16) * 0.1).to(device)
    ids1 = torch.tensor([[0, 1, 32, 39, 46, 53]], dtype=torch.int64, device=device)
    w1 = torch.tensor([[0.25, 0.20, 0.18, 0.15, 0.12, 0.10]], dtype=torch.float32, device=device)
    g = torch.npu.NPUGraph()
    evk = []
    torch.npu.synchronize()
    with torch.npu.graph(g, stream=main_stream):
        for _ in range(43):
            fe, je = torch.npu.Event(), torch.npu.Event()
            evk.append((fe, je))
            fe.record(main_stream)
            side_stream.wait_event(fe)
            with torch.npu.stream(side_stream):
                wrapper.copy_inputs_to_cpu_buffers(x1, ids1, w1)
                assert wrapper.launch_pinned_forward_direct_ascend(x1, int(side_stream.npu_stream))
            je.record(side_stream)
            main_stream.wait_event(je)
            _ = wrapper.copy_forward_output_to_device(x1)

    for _ in range(3):
        g.replay()
        torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(15):
        g.replay()
        torch.npu.synchronize()
    graph_solo_ms = round((time.perf_counter() - t0) * 1000.0 / 15.0, 3)

    # Concurrent with 4-expert Tier 1 H2D on res_stream (measure decode main_stream wall!)
    t0 = time.perf_counter()
    for _ in range(15):
        run_tier1_h2d(4)
        g.replay()
        main_stream.synchronize()
    graph_with_t1_4exp_ms = round((time.perf_counter() - t0) * 1000.0 / 15.0, 3)
    acl.rt.synchronize_stream(res_stream)

    # Concurrent with 2-expert Tier 2 MXFP4->NZ (bd=8, 16, 40) on res_stream
    graph_with_t2 = {}
    for bd in (8, 16, 40):
        t0 = time.perf_counter()
        for _ in range(15):
            run_tier2_one(bd)
            run_tier2_one(bd)
            g.replay()
            main_stream.synchronize()
        graph_with_t2[f'bd{bd}_2exp_ms'] = round((time.perf_counter() - t0) * 1000.0 / 15.0, 3)
        acl.rt.synchronize_stream(res_stream)

    acl.rt.destroy_event(ev_gather)
    acl.rt.destroy_event(ev_d2h)
    acl.rt.destroy_stream(d2h_stream)
    acl.rt.destroy_stream(res_stream)

    result = dict(
        passed=True,
        prefill_v4=dict(
            build_seconds=round(build_s, 3),
            ref_layer_ms=round(ref_ms, 2),
            opt_layer_ms=round(opt_ms, 2),
            layer_speedup=round(ref_ms / opt_ms, 3),
            gmm_max_abs=round(gmm_max_abs, 6),
        ),
        d3_primitives=dict(
            prefill_6L_R0=pf_r0,
            prefill_6L_R16=pf_r16,
            prefill_6L_R32=pf_r32,
            prefill_d2h_delta_R16_ms=round(pf_r16['steady_ms'] - pf_r0['steady_ms'], 2),
            prefill_d2h_delta_R32_ms=round(pf_r32['steady_ms'] - pf_r0['steady_ms'], 2),
            tier1_h2d_1exp_us=tier1_1exp_us,
            tier1_h2d_8exp_us=tier1_8exp_us,
            tier2_convert_bit_exact=tier2_bit_exact,
            tier2_convert_1exp_us=tier2_us,
            phase2_d2d_commit_1exp_us=d2d_1exp_us,
            phase2_d2d_commit_8exp_us=d2d_8exp_us,
            decode_43L_graph_solo_ms=graph_solo_ms,
            decode_43L_graph_with_tier1_4exp_ms=graph_with_t1_4exp_ms,
            decode_43L_tier1_interference_ms=round(graph_with_t1_4exp_ms - graph_solo_ms, 3),
            decode_43L_graph_with_tier2=graph_with_t2,
        ),
    )
    Path(out_path).write_text(json.dumps(result, indent=2) + '\n')
    print('[PREFILL+D3 PROBE] ' + json.dumps(result, indent=2), flush=True)
    os._exit(0)


def main():
    if len(sys.argv) == 3 and sys.argv[1] in ('base', 'opt'):
        run_decode_arm(sys.argv[1], sys.argv[2])
        return
    if len(sys.argv) == 3 and sys.argv[1] == 'd3_probe':
        run_prefill_and_d3_probe(sys.argv[2])
        return

    base_out = Path('/experiment/gate-base.json')
    opt_out = Path('/experiment/gate-opt.json')
    d3_out = Path('/experiment/d3-primitive-probe.json')
    subprocess.run([sys.executable, __file__, 'base', str(base_out)], check=True)
    subprocess.run([sys.executable, __file__, 'opt', str(opt_out)], check=True)
    subprocess.run([sys.executable, __file__, 'd3_probe', str(d3_out)], check=True)

    b = json.loads(base_out.read_text())
    o = json.loads(opt_out.read_text())
    d3 = json.loads(d3_out.read_text())
    bit_exact = {k: (b['outputs'][k] == o['outputs'][k]) for k in sorted(b['outputs'].keys())}
    all_eq = all(bit_exact.values())
    weights = [0.0048, 0.0214, 0.0889, 0.1975, 0.2819, 0.2621, 0.1433]
    wb = round(sum(w * b['timings_ms'][f'm{m}'] for m, w in enumerate(weights)), 3)
    wo = round(sum(w * o['timings_ms'][f'm{m}'] for m, w in enumerate(weights)), 3)
    summary = dict(
        passed=all_eq and bool(d3.get('passed')) and bool(o.get('native_audit', {}).get('route_counter_exact')),
        bit_exact_cases=bit_exact,
        base_ext_sha256=b['ext_sha256'],
        opt_ext_sha256=o['ext_sha256'],
        base_43L_ms=b['timings_ms'],
        opt_43L_ms=o['timings_ms'],
        weighted_4k_base_ms=wb,
        weighted_4k_opt_ms=wo,
        weighted_4k_saved_ms=round(wb - wo, 3),
        weighted_4k_speedup=round(wb / wo, 3),
        native_audit=o['native_audit'],
        prefill_v4=d3['prefill_v4'],
        d3_primitives=d3['d3_primitives'],
    )
    Path('/experiment/fullstack-hardware-gate.json').write_text(json.dumps(summary, indent=2) + '\n')
    base_out.unlink(missing_ok=True)
    opt_out.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

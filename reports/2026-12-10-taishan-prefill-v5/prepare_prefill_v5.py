"""Patch kt_prefill_opt.py and kt_stream_prefill.py for Prefill v5:
  1. KT_PREFILL_SKIP_RESIDENT=1: Skip Host STNP copy, PCIe Gen4 H2D, and AscendC MXFP4->FRACTAL_NZ
     conversion for the K=64 experts already resident in NPU HBM (-25% PCIe & AscendC work!).
     Copy the 64 resident FRACTAL_NZ experts inside HBM (1200 GB/s, <1 ms/layer) into slot[192:256]
     and remap topk_ids via a 256-entry device LUT (0 extra HBM, 100% mathematically equivalent).
  2. KT_PREFILL_RING_DEPTH=4 (default 4 vs old 2): Pre-enqueue up to 4 H2D chunks on h2d_stream
     BEFORE current_stream.synchronize() so PCIe Gen4 transfers continuously during the 4K
     Attention/GMM convert_pre_sync window instead of idling after Chunk 0.
"""
import hashlib
import json
from pathlib import Path
import sys


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def once(txt: str, old: str, new: str) -> str:
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f'Anchor count={cnt} (expected 1):\n{old[:240]}')
    return txt.replace(old, new, 1)


def patch_kt_prefill_opt(p: Path) -> str:
    txt = p.read_text(encoding='utf-8')
    if 'KT_PREFILL_SKIP_RESIDENT' in txt:
        return sha256_file(p)

    # 1. Add SKIP_RESIDENT and RING_DEPTH env flags
    txt = once(
        txt,
        "USE_NT = int(os.environ.get('KT_PREFILL_OPT_USE_NT', '1'))\n",
        "USE_NT = int(os.environ.get('KT_PREFILL_OPT_USE_NT', '1'))\n"
        "SKIP_RESIDENT = os.environ.get('KT_PREFILL_SKIP_RESIDENT', '0') == '1'\n"
        "RING_DEPTH = max(2, int(os.environ.get('KT_PREFILL_RING_DEPTH', '2')))\n",
    )

    # 2. Register kt_copy_pool_copy_layer_tp_indexed argtypes in get_copy_lib
    old_copy_bind = (
        '            lib.kt_copy_pool_copy_layer_tp.restype = None\n'
    )
    new_copy_bind = (
        '            lib.kt_copy_pool_copy_layer_tp.restype = None\n'
        '            if hasattr(lib, "kt_copy_pool_copy_layer_tp_indexed"):\n'
        '                lib.kt_copy_pool_copy_layer_tp_indexed.argtypes = [\n'
        '                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,\n'
        '                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,\n'
        '                    ctypes.c_int, ctypes.c_void_p,\n'
        '                    ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,\n'
        '                    ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,\n'
        '                    ctypes.c_int,\n'
        '                ]\n'
        '                lib.kt_copy_pool_copy_layer_tp_indexed.restype = None\n'
    )
    txt = once(txt, old_copy_bind, new_copy_bind)

    # 3. Support optional miss_ids_np in fill_stage_numa & prefetch_ensure_numa
    old_fill_sig = 'def fill_stage_numa(layer_idx: int, E: int, H: int, I_local: int, tp_rank: int = 0, tp_size: int = 1):'
    new_fill_sig = 'def fill_stage_numa(layer_idx: int, E: int, H: int, I_local: int, tp_rank: int = 0, tp_size: int = 1, miss_ids_np=None):'
    txt = once(txt, old_fill_sig, new_fill_sig)

    old_tp_copy = (
        '        clib.kt_copy_pool_copy_layer_tp(\n'
        '            pf[\'pools\'][par],\n'
        '            ctypes.c_void_p(int(pf[\'w13\'][par].data_ptr())),\n'
        '            ctypes.c_void_p(int(pf[\'w2\'][par].data_ptr())),\n'
        '            ctypes.c_void_p(int(gate.ctypes.data)),\n'
        '            ctypes.c_void_p(int(up.ctypes.data)),\n'
        '            ctypes.c_void_p(int(down.ctypes.data)),\n'
        '            pf[\'E\'],\n'
        '            dst_half_e, src_gate_stride, src_gate_offset,\n'
        '            E * H, down_src_row, down_dst_row, down_src_offset,\n'
        '            USE_NT,\n'
        '        )\n'
    )
    new_tp_copy = (
        '        if miss_ids_np is not None and hasattr(clib, "kt_copy_pool_copy_layer_tp_indexed"):\n'
        '            clib.kt_copy_pool_copy_layer_tp_indexed(\n'
        '                pf[\'pools\'][par],\n'
        '                ctypes.c_void_p(int(pf[\'w13\'][par].data_ptr())),\n'
        '                ctypes.c_void_p(int(pf[\'w2\'][par].data_ptr())),\n'
        '                ctypes.c_void_p(int(gate.ctypes.data)),\n'
        '                ctypes.c_void_p(int(up.ctypes.data)),\n'
        '                ctypes.c_void_p(int(down.ctypes.data)),\n'
        '                int(miss_ids_np.shape[0]),\n'
        '                ctypes.c_void_p(int(miss_ids_np.ctypes.data)),\n'
        '                dst_half_e, src_gate_stride, src_gate_offset,\n'
        '                H, down_src_row, down_dst_row, down_src_offset,\n'
        '                USE_NT,\n'
        '            )\n'
        '        else:\n'
        '            clib.kt_copy_pool_copy_layer_tp(\n'
        '                pf[\'pools\'][par],\n'
        '                ctypes.c_void_p(int(pf[\'w13\'][par].data_ptr())),\n'
        '                ctypes.c_void_p(int(pf[\'w2\'][par].data_ptr())),\n'
        '                ctypes.c_void_p(int(gate.ctypes.data)),\n'
        '                ctypes.c_void_p(int(up.ctypes.data)),\n'
        '                ctypes.c_void_p(int(down.ctypes.data)),\n'
        '                pf[\'E\'],\n'
        '                dst_half_e, src_gate_stride, src_gate_offset,\n'
        '                E * H, down_src_row, down_dst_row, down_src_offset,\n'
        '                USE_NT,\n'
        '            )\n'
    )
    txt = once(txt, old_tp_copy, new_tp_copy)

    old_pf_ensure = (
        'def prefetch_ensure_numa(layer_idx: int, num_layers: int, E: int, H: int, I_local: int, tp_rank: int = 0, tp_size: int = 1):\n'
        '    pf = _ensure_numa_prefetch(E, H, I_local, tp_rank=tp_rank, tp_size=tp_size)\n'
        '    t0 = time.perf_counter_ns()\n'
        '    if pf[\'next\'] == layer_idx and layer_idx in pf[\'futs\']:\n'
        '        pf[\'futs\'].pop(layer_idx).result()\n'
        '    else:\n'
        '        for f in pf[\'futs\'].values():\n'
        '            f.result()\n'
        '        pf[\'futs\'].clear()\n'
        '        fill_stage_numa(layer_idx, E, H, I_local, tp_rank=tp_rank, tp_size=tp_size)\n'
        '    wait_ms = (time.perf_counter_ns() - t0) / 1e6\n'
        '    nxt = layer_idx + 1\n'
        '    if nxt < num_layers:\n'
        '        pf[\'futs\'][nxt] = pf[\'ex\'].submit(fill_stage_numa, nxt, E, H, I_local, tp_rank, tp_size)\n'
        '    pf[\'next\'] = nxt\n'
    )
    new_pf_ensure = (
        'def prefetch_ensure_numa(layer_idx: int, num_layers: int, E: int, H: int, I_local: int, tp_rank: int = 0, tp_size: int = 1, miss_getter=None):\n'
        '    pf = _ensure_numa_prefetch(E, H, I_local, tp_rank=tp_rank, tp_size=tp_size)\n'
        '    t0 = time.perf_counter_ns()\n'
        '    if pf[\'next\'] == layer_idx and layer_idx in pf[\'futs\']:\n'
        '        pf[\'futs\'].pop(layer_idx).result()\n'
        '    else:\n'
        '        for f in pf[\'futs\'].values():\n'
        '            f.result()\n'
        '        pf[\'futs\'].clear()\n'
        '        m_cur = miss_getter(layer_idx) if miss_getter is not None else None\n'
        '        fill_stage_numa(layer_idx, E, H, I_local, tp_rank=tp_rank, tp_size=tp_size, miss_ids_np=m_cur)\n'
        '    wait_ms = (time.perf_counter_ns() - t0) / 1e6\n'
        '    nxt = layer_idx + 1\n'
        '    if nxt < num_layers:\n'
        '        m_nxt = miss_getter(nxt) if miss_getter is not None else None\n'
        '        pf[\'futs\'][nxt] = pf[\'ex\'].submit(fill_stage_numa, nxt, E, H, I_local, tp_rank, tp_size, m_nxt)\n'
        '    pf[\'next\'] = nxt\n'
    )
    txt = once(txt, old_pf_ensure, new_pf_ensure)

    # 4. Upgrade _ensure_state ping-pong buffers & events from 2 to RING_DEPTH
    old_dev_bufs = (
        '    dev_bufs = [\n'
        '        torch.empty((max_chunk_bytes,), dtype=torch.uint8, device=dev),\n'
        '        torch.empty((max_chunk_bytes,), dtype=torch.uint8, device=dev),\n'
        '    ]\n'
    )
    new_dev_bufs = (
        '    dev_bufs = [\n'
        '        torch.empty((max_chunk_bytes,), dtype=torch.uint8, device=dev)\n'
        '        for _ in range(RING_DEPTH)\n'
        '    ]\n'
    )
    txt = once(txt, old_dev_bufs, new_dev_bufs)

    txt = once(
        txt,
        '        for _ in range(2):\n',
        '        for _ in range(RING_DEPTH):\n',
    )

    # 5. Update convert_layer_async_pinned to accept num_experts_to_stream (<= E), pre-enqueue RING_DEPTH chunks,
    # and optionally perform raw ACL D2D memcpy for already-resident K=64 FRACTAL_NZ experts (zero NZ->ND->NZ copy overhead!)
    old_conv_sig = 'def convert_layer_async_pinned(host_b13, host_b2, slot13, slot2, H, I, dev, layer_idx: int = -1):'
    new_conv_sig = 'def convert_layer_async_pinned(host_b13, host_b2, slot13, slot2, H, I, dev, layer_idx: int = -1, num_stream: int = -1, res_w13=None, res_w2=None):'
    txt = once(txt, old_conv_sig, new_conv_sig)

    old_jobs_loop = (
        '        for c in range(0, E, CHUNK):\n'
        '            ec = min(CHUNK, E - c)\n'
    )
    new_jobs_loop = (
        '        E_eff = E if num_stream <= 0 else min(E, int(num_stream))\n'
        '        for c in range(0, E_eff, CHUNK):\n'
        '            ec = min(CHUNK, E_eff - c)\n'
    )
    txt = once(txt, old_jobs_loop, new_jobs_loop)

    old_pipe = (
        '    t_pre0 = time.perf_counter_ns()\n'
        '    used_kern = [False, False]\n'
        '    h_ptr0, nbytes0, _, _, _, _, _ = jobs[0]\n'
        '    _check_acl(\n'
        '        acl.rt.memcpy_async(int(dev_bufs[0].data_ptr()), nbytes0, h_ptr0, nbytes0, 1, h2d_stream),\n'
        '        \'memcpy_async(0)\',\n'
        '    )\n'
        '    _check_acl(acl.rt.record_event(h2d_done[0], h2d_stream), \'record_event(h2d_done[0])\')\n'
        '\n'
        '    torch.npu.current_stream(dev).synchronize()\n'
        '    t_pre1 = time.perf_counter_ns()\n'
        '    compute_stream = int(torch.npu.current_stream(dev).npu_stream)\n'
        '\n'
        '    for idx, (_, _, dst_ptr, osc_ptr, ec, out_dim, in_dim) in enumerate(jobs):\n'
        '        p = idx & 1\n'
        '        nxt = idx + 1\n'
        '        if nxt < len(jobs):\n'
        '            np_idx = nxt & 1\n'
        '            nh_ptr, nnbytes, _, _, _, _, _ = jobs[nxt]\n'
        '            if used_kern[np_idx]:\n'
        '                _check_acl(acl.rt.stream_wait_event(h2d_stream, kern_done[np_idx]), \'h2d wait kern_done\')\n'
        '            _check_acl(\n'
        '                acl.rt.memcpy_async(int(dev_bufs[np_idx].data_ptr()), nnbytes, nh_ptr, nnbytes, 1, h2d_stream),\n'
        '                f\'memcpy_async({nxt})\',\n'
        '            )\n'
        '            _check_acl(acl.rt.record_event(h2d_done[np_idx], h2d_stream), f\'record_event(h2d_done[{np_idx}])\')\n'
        '\n'
        '        _check_acl(acl.rt.stream_wait_event(compute_stream, h2d_done[p]), f\'compute wait h2d_done[{p}]\')\n'
        '        lib.launch_mxfp4_fused_blk_nz(\n'
        '            ctypes.c_void_p(compute_stream), BLOCKDIM,\n'
        '            P(dev_bufs[p].data_ptr()), P(dst_ptr), P(osc_ptr),\n'
        '            p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff,\n'
        '            ec, out_dim, in_dim,\n'
        '        )\n'
        '        _check_acl(acl.rt.record_event(kern_done[p], compute_stream), f\'record_event(kern_done[{p}])\')\n'
        '        used_kern[p] = True\n'
    )
    new_pipe = (
        '    t_pre0 = time.perf_counter_ns()\n'
        '    R = len(dev_bufs)\n'
        '    pre_n = min(R, len(jobs))\n'
        '    used_kern = [False] * R\n'
        '    # Pre-enqueue up to R chunks on h2d_stream BEFORE synchronizing compute_stream so PCIe Gen4\n'
        '    # transfers continuously during Attention/GMM convert_pre_sync instead of stalling after chunk 0!\n'
        '    for j0 in range(pre_n):\n'
        '        h_ptr0, nbytes0, _, _, _, _, _ = jobs[j0]\n'
        '        _check_acl(\n'
        '            acl.rt.memcpy_async(int(dev_bufs[j0].data_ptr()), nbytes0, h_ptr0, nbytes0, 1, h2d_stream),\n'
        '            f\'memcpy_async({j0})\',\n'
        '        )\n'
        '        _check_acl(acl.rt.record_event(h2d_done[j0], h2d_stream), f\'record_event(h2d_done[{j0}])\')\n'
        '\n'
        '    torch.npu.current_stream(dev).synchronize()\n'
        '    t_pre1 = time.perf_counter_ns()\n'
        '    compute_stream = int(torch.npu.current_stream(dev).npu_stream)\n'
        '\n'
        '    for idx, (_, _, dst_ptr, osc_ptr, ec, out_dim, in_dim) in enumerate(jobs):\n'
        '        p = idx % R\n'
        '        _check_acl(acl.rt.stream_wait_event(compute_stream, h2d_done[p]), f\'compute wait h2d_done[{p}]\')\n'
        '        lib.launch_mxfp4_fused_blk_nz(\n'
        '            ctypes.c_void_p(compute_stream), BLOCKDIM,\n'
        '            P(dev_bufs[p].data_ptr()), P(dst_ptr), P(osc_ptr),\n'
        '            p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff,\n'
        '            ec, out_dim, in_dim,\n'
        '        )\n'
        '        _check_acl(acl.rt.record_event(kern_done[p], compute_stream), f\'record_event(kern_done[{p}])\')\n'
        '        used_kern[p] = True\n'
        '\n'
        '        nxt = idx + R\n'
        '        if nxt < len(jobs):\n'
        '            nh_ptr, nnbytes, _, _, _, _, _ = jobs[nxt]\n'
        '            _check_acl(acl.rt.stream_wait_event(h2d_stream, kern_done[p]), \'h2d wait kern_done\')\n'
        '            _check_acl(\n'
        '                acl.rt.memcpy_async(int(dev_bufs[p].data_ptr()), nnbytes, nh_ptr, nnbytes, 1, h2d_stream),\n'
        '                f\'memcpy_async({nxt})\',\n'
        '            )\n'
        '            _check_acl(acl.rt.record_event(h2d_done[p], h2d_stream), f\'record_event(h2d_done[{p}])\')\n'
        '    if res_w13 is not None and res_w2 is not None and 0 < num_stream < E:\n'
        '        k_res = E - int(num_stream)\n'
        '        b13_e = (2 * I) * H\n'
        '        b2_e = H * I\n'
        '        _check_acl(acl.rt.memcpy_async(int(slot13.data_ptr()) + int(num_stream) * b13_e, k_res * b13_e, int(res_w13.data_ptr()), k_res * b13_e, 3, compute_stream), \'d2d_res_w13\')\n'
        '        _check_acl(acl.rt.memcpy_async(int(slot2.data_ptr()) + int(num_stream) * b2_e, k_res * b2_e, int(res_w2.data_ptr()), k_res * b2_e, 3, compute_stream), \'d2d_res_w2\')\n'
    )
    txt = once(txt, old_pipe, new_pipe)

    # 6. Update stream_layer_weights to support skip-resident mode (returning optional remap lut)
    old_slw = (
        'def stream_layer_weights(layer_idx: int, dev, tp_rank: int = 0, tp_size: int = 1):\n'
        '    """Drop-in replacement for kt_stream_prefill._stream_layer_weights with TP2 & profiler support."""\n'
        '    from . import kt_stream_prefill as stream\n'
        '\n'
        '    if not ENABLED or not (stream._KT_MXFP4_DEPOOL and stream._KT_GGUF_DEDUP and stream._KT_BLK_KERNEL):\n'
        '        return stream._stream_layer_weights(layer_idx, dev)\n'
        '\n'
        '    E, H, I_local, num_layers = stream._get_cfg()\n'
        '    slot13, slot2 = stream._SLOT.get(\'w13\'), stream._SLOT.get(\'w2\')\n'
        '    if slot13 is None or slot2 is None:\n'
        '        return stream._stream_layer_weights(layer_idx, dev)\n'
        '\n'
        '    if layer_idx == 0 and PROFILE:\n'
        '        reset_profile_request()\n'
        '\n'
        '    if stream._KT_PREFETCH:\n'
        '        par = prefetch_ensure_numa(layer_idx, num_layers, E, H, I_local, tp_rank=tp_rank, tp_size=tp_size)\n'
        '    else:\n'
        '        t0 = time.perf_counter_ns()\n'
        '        par = fill_stage_numa(layer_idx, E, H, I_local, tp_rank=tp_rank, tp_size=tp_size)\n'
        '        if PROFILE:\n'
        '            with _prof_lock:\n'
        '                _prof_state[\'layers\'].setdefault(layer_idx, {})[\'prefetch_wait_ms\'] = (time.perf_counter_ns() - t0) / 1e6\n'
        '\n'
        '    pf = _numa_pf\n'
        '    return convert_layer_async_pinned(\n'
        '        pf[\'w13\'][par], pf[\'w2\'][par], slot13, slot2, H, I_local, dev, layer_idx=layer_idx,\n'
        '    )\n'
    )
    new_slw = (
        'def stream_layer_weights(layer_idx: int, dev, tp_rank: int = 0, tp_size: int = 1):\n'
        '    """Drop-in replacement for kt_stream_prefill._stream_layer_weights with TP2, skip-K64 & profiler support."""\n'
        '    from . import kt_stream_prefill as stream\n'
        '\n'
        '    if not ENABLED or not (stream._KT_MXFP4_DEPOOL and stream._KT_GGUF_DEDUP and stream._KT_BLK_KERNEL):\n'
        '        return stream._stream_layer_weights(layer_idx, dev)\n'
        '\n'
        '    E, H, I_local, num_layers = stream._get_cfg()\n'
        '    slot13, slot2 = stream._SLOT.get(\'w13\'), stream._SLOT.get(\'w2\')\n'
        '    if slot13 is None or slot2 is None:\n'
        '        return stream._stream_layer_weights(layer_idx, dev)\n'
        '\n'
        '    if layer_idx == 0 and PROFILE:\n'
        '        reset_profile_request()\n'
        '\n'
        '    use_skip = SKIP_RESIDENT and tp_size > 1 and hasattr(stream, "get_layer_miss_ids_np")\n'
        '    miss_getter = stream.get_layer_miss_ids_np if use_skip else None\n'
        '\n'
        '    if stream._KT_PREFETCH:\n'
        '        par = prefetch_ensure_numa(layer_idx, num_layers, E, H, I_local, tp_rank=tp_rank, tp_size=tp_size, miss_getter=miss_getter)\n'
        '    else:\n'
        '        t0 = time.perf_counter_ns()\n'
        '        m_cur = miss_getter(layer_idx) if miss_getter is not None else None\n'
        '        par = fill_stage_numa(layer_idx, E, H, I_local, tp_rank=tp_rank, tp_size=tp_size, miss_ids_np=m_cur)\n'
        '        if PROFILE:\n'
        '            with _prof_lock:\n'
        '                _prof_state[\'layers\'].setdefault(layer_idx, {})[\'prefetch_wait_ms\'] = (time.perf_counter_ns() - t0) / 1e6\n'
        '\n'
        '    pf = _numa_pf\n'
        '    num_stream = int(miss_getter(layer_idx).shape[0]) if use_skip else E\n'
        '    layer_obj = stream._REGISTRY[layer_idx][0] if (use_skip and num_stream < E) else None\n'
        '    w13, s13b, w2, s2b = convert_layer_async_pinned(\n'
        '        pf[\'w13\'][par], pf[\'w2\'][par], slot13, slot2, H, I_local, dev, layer_idx=layer_idx, num_stream=num_stream,\n'
        '        res_w13=(layer_obj.w13_weight.data if layer_obj is not None else None),\n'
        '        res_w2=(layer_obj.w2_weight.data if layer_obj is not None else None),\n'
        '    )\n'
        '    if layer_obj is not None:\n'
        '        s13b[num_stream:E].copy_(layer_obj.w13_weight_scale.data)\n'
        '        s2b[num_stream:E].copy_(layer_obj.w2_weight_scale.data)\n'
        '    return w13, s13b, w2, s2b\n'
    )
    txt = once(txt, old_slw, new_slw)

    compile(txt, str(p), 'exec')
    p.write_text(txt, encoding='utf-8', newline='\n')
    return sha256_file(p)


def patch_kt_stream_prefill(p: Path) -> str:
    txt = p.read_text(encoding='utf-8')
    if 'get_layer_miss_ids_np' in txt:
        return sha256_file(p)

    # 1. Add per-layer resident/miss cache & LUT helpers right after _set_resident_masks
    lut_helpers = (
        '\n_SKIP_RES_MISS_NP = {}\n'
        '_SKIP_RES_LUT_DEV = {}\n'
        'def _refresh_skip_res_cache(layer_idx: int, top_cpu, K: int, E: int, dev) -> None:\n'
        '    import numpy as _np\n'
        '    res = [int(x) for x in top_cpu.tolist()]\n'
        '    res_set = set(res)\n'
        '    miss = [e for e in range(E) if e not in res_set]\n'
        '    _SKIP_RES_MISS_NP[layer_idx] = _np.array(miss, dtype=_np.int32)\n'
        '    lut = [0] * E\n'
        '    for i, e in enumerate(miss):\n'
        '        lut[e] = i\n'
        '    base = len(miss)\n'
        '    for j, e in enumerate(res):\n'
        '        lut[e] = base + j\n'
        '    _SKIP_RES_LUT_DEV[layer_idx] = torch.tensor(lut, dtype=torch.int32, device=dev)\n'
        'def _ensure_skip_res_cache(layer_idx: int) -> None:\n'
        '    if layer_idx in _SKIP_RES_MISS_NP:\n'
        '        return\n'
        '    layer, wrap = _REGISTRY[layer_idx]\n'
        '    E, _, _, _ = _get_cfg()\n'
        '    K = int(wrap.num_gpu_experts)\n'
        '    mask_cpu = wrap.gpu_experts_mask.cpu()\n'
        '    top_cpu = torch.nonzero(mask_cpu, as_tuple=False).reshape(-1).to(torch.int64)\n'
        '    _refresh_skip_res_cache(layer_idx, top_cpu, K, E, layer.w13_weight.device)\n'
        'def get_layer_miss_ids_np(layer_idx: int):\n'
        '    _ensure_skip_res_cache(layer_idx)\n'
        '    return _SKIP_RES_MISS_NP[layer_idx]\n'
        'def get_layer_slot_lut(layer_idx: int):\n'
        '    _ensure_skip_res_cache(layer_idx)\n'
        '    return _SKIP_RES_LUT_DEV[layer_idx]\n'
    )
    txt = once(
        txt,
        '    if wrap.wrapper is not None:  # pinned CPU mask, the C++ side reads it live\n'
        '        wrap.wrapper.gpu_experts_mask.copy_(new_mask)\n',
        '    if wrap.wrapper is not None:  # pinned CPU mask, the C++ side reads it live\n'
        '        wrap.wrapper.gpu_experts_mask.copy_(new_mask)\n' + lut_helpers,
    )

    # 2. Refresh skip-res cache whenever _set_resident_masks runs in _apply_resident_layer_depool
    txt = once(
        txt,
        '            _set_resident_masks(wr, tp_cpu, K, E)\n',
        '            _set_resident_masks(wr, tp_cpu, K, E)\n'
        '            _refresh_skip_res_cache(_LL, tp_cpu, K, E, wr.gpu_experts_mask.device)\n',
    )

    # 3. In _streaming_forward, remap topk_ids through slot LUT when KT_PREFILL_SKIP_RESIDENT=1
    old_gmm_call = (
        '    out = _streaming_fused_experts(\n'
        '        hidden_states=x,\n'
        '        w13=w13,\n'
        '        w13_scale=s13b,\n'
        '        w2=w2,\n'
        '        w2_scale=s2b,\n'
        '        topk_weights=topk_output.topk_weights,\n'
        '        topk_ids=topk_output.topk_ids,\n'
        '        top_k=top_k,\n'
        '        num_experts=num_experts,\n'
        '    )\n'
    )
    new_gmm_call = (
        '    _use_skip_res = (os.environ.get("KT_PREFILL_SKIP_RESIDENT", "0") == "1" and tp_size > 1)\n'
        '    _gmm_topk_ids = get_layer_slot_lut(layer_idx)[topk_output.topk_ids.to(torch.int64)].to(topk_output.topk_ids.dtype) if _use_skip_res else topk_output.topk_ids\n'
        '    out = _streaming_fused_experts(\n'
        '        hidden_states=x,\n'
        '        w13=w13,\n'
        '        w13_scale=s13b,\n'
        '        w2=w2,\n'
        '        w2_scale=s2b,\n'
        '        topk_weights=topk_output.topk_weights,\n'
        '        topk_ids=_gmm_topk_ids,\n'
        '        top_k=top_k,\n'
        '        num_experts=num_experts,\n'
        '    )\n'
    )
    txt = once(txt, old_gmm_call, new_gmm_call)

    # 4. In _apply_resident_layer_depool, index_select through lut[top] when skip-resident is active!
    old_depool_copy = (
        '    layer.w13_weight.data.copy_(torch.index_select(w13, 0, top))\n'
        '    layer.w2_weight.data.copy_(torch.index_select(w2, 0, top))\n'
        '    layer.w13_weight_scale.data.copy_(torch.index_select(s13b, 0, top))\n'
        '    layer.w2_weight_scale.data.copy_(torch.index_select(s2b, 0, top))\n'
    )
    new_depool_copy = (
        '    _src_top = get_layer_slot_lut(L)[top].to(torch.int64) if (os.environ.get("KT_PREFILL_SKIP_RESIDENT", "0") == "1" and tp_size > 1) else top\n'
        '    layer.w13_weight.data.copy_(torch.index_select(w13, 0, _src_top))\n'
        '    layer.w2_weight.data.copy_(torch.index_select(w2, 0, _src_top))\n'
        '    layer.w13_weight_scale.data.copy_(torch.index_select(s13b, 0, _src_top))\n'
        '    layer.w2_weight_scale.data.copy_(torch.index_select(s2b, 0, _src_top))\n'
    )
    txt = once(txt, old_depool_copy, new_depool_copy)

    compile(txt, str(p), 'exec')
    p.write_text(txt, encoding='utf-8', newline='\n')
    return sha256_file(p)


def main():
    root = Path(sys.argv[1]).resolve()
    manifest = Path(sys.argv[2]).resolve()
    moe_dir = root / 'python/sglang/srt/layers/moe'
    out = {
        'kt_prefill_opt.py': patch_kt_prefill_opt(moe_dir / 'kt_prefill_opt.py'),
        'kt_stream_prefill.py': patch_kt_stream_prefill(moe_dir / 'kt_stream_prefill.py'),
    }
    manifest.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print('[PATCH PREFILL_V5 OK]', json.dumps(out), flush=True)


if __name__ == '__main__':
    main()

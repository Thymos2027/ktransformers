# SPDX-License-Identifier: Apache-2.0
"""Prefill v4 (TP2 + zero-extra-sync profiler): Direct-FRACTAL_NZ AscendC + async H2D + NUMA STNP prefetch.

When KT_TP2_PREFILL_PROFILE=1, records host-side timings at existing natural boundaries ONLY
(zero additional device/stream synchronizations):
  - init_pf_ms:           one-time pinned host buffer alloc + zero_ + pthread copy pool creation
  - init_acl_ms:          one-time ACL h2d stream/events + LUT init
  - bg_gguf_open_ms[L]:   GGUFReader open + tensor view lookup inside background staging thread
  - bg_stage_ms[L]:       actual C++ STNP host copy duration inside background staging thread
  - prefetch_wait_ms[L]:  critical-path wait on layer L's staging future (or cold sync fill)
  - convert_pre_sync_ms:  existing torch.npu.current_stream(dev).synchronize() wait before overwrite
  - convert_exec_ms:      existing H2D+AscendC chunked pipeline until acl.rt.synchronize_stream()
  - convert_cast_ms:      osc13/osc2 fp32->bf16 cast enqueue
"""
import atexit
import concurrent.futures
import ctypes
import logging
import os
from pathlib import Path
import subprocess
import threading
import time

logger = logging.getLogger(__name__)
ENABLED = os.environ.get('KT_PREFILL_OPT') == '1'
PROFILE = os.environ.get('KT_TP2_PREFILL_PROFILE') == '1'
CHUNK = int(os.environ.get('KT_PREFILL_OPT_CHUNK', '8'))
BLOCKDIM = int(os.environ.get('KT_PREFILL_OPT_BLOCKDIM', '40'))
COPY_THREADS = int(os.environ.get('KT_PREFILL_OPT_COPY_THREADS', '24'))
USE_NT = int(os.environ.get('KT_PREFILL_OPT_USE_NT', '1'))
NUMA_PAIR_ENV = os.environ.get('KT_PREFILL_OPT_NUMA_PAIR', '2,3')
NUMA_PAIRS_ENV = os.environ.get('KT_PREFILL_OPT_NUMA_PAIRS', '0,1;2,3')
_FP4 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

_lib = None
_lib_lock = threading.Lock()
_copy_lib = None
_copy_lock = threading.Lock()
_state = {}
_numa_pf = {}
_prof_lock = threading.Lock()
_prof_state = {
    'init_pf_ms': 0.0,
    'init_acl_ms': 0.0,
    'bg_gguf_ms': {},
    'bg_copy_ms': {},
    'layers': {},
}


def reset_profile_request():
    with _prof_lock:
        _prof_state['init_pf_ms'] = 0.0
        _prof_state['init_acl_ms'] = 0.0
        _prof_state['bg_gguf_ms'].clear()
        _prof_state['bg_copy_ms'].clear()
        _prof_state['layers'].clear()


def snapshot_profile_request():
    with _prof_lock:
        return dict(
            init_pf_ms=_prof_state['init_pf_ms'],
            init_acl_ms=_prof_state['init_acl_ms'],
            bg_gguf_ms=dict(_prof_state['bg_gguf_ms']),
            bg_copy_ms=dict(_prof_state['bg_copy_ms']),
            layers={k: dict(v) for k, v in _prof_state['layers'].items()},
        )


def _cann_home():
    return os.environ.get('ASCEND_TOOLKIT_HOME', '/usr/local/Ascend/ascend-toolkit/latest')


def _src_path():
    override = os.environ.get('KT_PREFILL_OPT_SRC')
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / 'mxfp4_fused_fast.cpp'


def _copy_src_path():
    override = os.environ.get('KT_PREFILL_OPT_COPY_SRC')
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / 'kt_host_copy.cpp'


def _so_dir():
    base = Path(os.environ.get('KT_MXFP4_SO_DIR', '/experiment/mxfp4-kernel'))
    base.mkdir(parents=True, exist_ok=True)
    return base


def _build_ascendc(src: Path, so: Path):
    cann = _cann_home()
    tk = f'{cann}/aarch64-linux/tikcpp'
    inc = [
        f'{tk}/tikcfw',
        f'{tk}/tikcfw/impl',
        f'{tk}/tikcfw/interface',
        f'{tk}/tikcfw/lib',
        f'{cann}/aarch64-linux/include',
    ]
    cmd = [
        'bisheng', '-x', 'asc', '--cce-aicore-arch=dav-c220',
        '-O2', '-std=c++17', '-fPIC', '-shared',
        *[f'-I{p}' for p in inc],
        str(src), '-o', str(so),
        f'-L{cann}/aarch64-linux/lib64', '-lruntime', '-lascendcl',
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f'bisheng failed to build {src.name} (exit {proc.returncode}): '
            f'{proc.stderr.decode("utf-8", "replace")[-2000:]}'
        )


def _build_host_copy(src: Path, so: Path):
    cmd = ['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-pthread', str(src), '-o', str(so)]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f'g++ failed to build {src.name} (exit {proc.returncode}): '
            f'{proc.stderr.decode("utf-8", "replace")[-2000:]}'
        )


def get_lib():
    global _lib
    if _lib is not None:
        return _lib
    with _lib_lock:
        if _lib is None:
            src = _src_path()
            so = _so_dir() / 'libmxfp4fast.so'
            if not so.exists() or (src.exists() and so.stat().st_mtime < src.stat().st_mtime):
                _build_ascendc(src, so)
            lib = ctypes.CDLL(str(so))
            lib.launch_mxfp4_fused_blk_nz.restype = None
            lib.launch_mxfp4_fused_blk_nz.argtypes = (
                [ctypes.c_void_p, ctypes.c_uint32]
                + [ctypes.c_void_p] * 9
                + [ctypes.c_uint32] * 3
            )
            _lib = lib
    return _lib


def get_copy_lib():
    global _copy_lib
    if _copy_lib is not None:
        return _copy_lib
    with _copy_lock:
        if _copy_lib is None:
            src = _copy_src_path()
            so = _so_dir() / 'libkthostcopy.so'
            if not so.exists() or (src.exists() and so.stat().st_mtime < src.stat().st_mtime):
                _build_host_copy(src, so)
            lib = ctypes.CDLL(str(so))
            lib.kt_copy_pool_create.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            lib.kt_copy_pool_create.restype = ctypes.c_void_p
            lib.kt_copy_pool_copy_layer.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int,
            ]
            lib.kt_copy_pool_copy_layer.restype = None
            lib.kt_copy_pool_copy_layer_tp.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                ctypes.c_int,
            ]
            lib.kt_copy_pool_copy_layer_tp.restype = None
            lib.kt_copy_pool_destroy.argtypes = [ctypes.c_void_p]
            lib.kt_copy_pool_destroy.restype = None
            _copy_lib = lib
    return _copy_lib


def _parse_cpulist(spec: str):
    cpus = []
    for part in spec.strip().split(','):
        if not part:
            continue
        if '-' in part:
            lo, hi = part.split('-', 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus


def _node_cpus(node_id: int):
    p = Path(f'/sys/devices/system/node/node{node_id}/cpulist')
    if p.is_file():
        return _parse_cpulist(p.read_text())
    return []


def _numa_pair_for_rank(tp_rank: int, tp_size: int) -> str:
    if tp_size > 1:
        raw = os.environ.get('KT_PREFILL_OPT_NUMA_PAIRS', NUMA_PAIRS_ENV)
        parts = [p.strip() for p in raw.split(';') if p.strip()]
        if tp_rank < len(parts):
            return parts[tp_rank]
    return os.environ.get('KT_PREFILL_OPT_NUMA_PAIR', NUMA_PAIR_ENV)


def _resolve_numa_pair(numa_pair_spec: str):
    desired = [int(x.strip()) for x in numa_pair_spec.split(',') if x.strip()]
    if len(desired) == 2 and _node_cpus(desired[0]) and _node_cpus(desired[1]):
        return (desired[0], desired[1])
    nodes = []
    root = Path('/sys/devices/system/node')
    if root.is_dir():
        for entry in sorted(root.iterdir()):
            if entry.name.startswith('node') and entry.name[4:].isdigit():
                nid = int(entry.name[4:])
                if _node_cpus(nid):
                    nodes.append(nid)
    if len(nodes) >= 2:
        return (nodes[-2], nodes[-1])
    if len(nodes) == 1:
        return (nodes[0], nodes[0])
    return (-1, -1)


def _alloc_pinned_on_node(shape, node_id: int):
    import torch

    cpus = _node_cpus(node_id) if node_id >= 0 else []
    old_aff = None
    if cpus and hasattr(os, 'sched_getaffinity'):
        try:
            old_aff = os.sched_getaffinity(0)
            os.sched_setaffinity(0, set(cpus))
        except Exception:
            old_aff = None
    try:
        t = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
        t.zero_()
        return t
    finally:
        if old_aff is not None:
            try:
                os.sched_setaffinity(0, old_aff)
            except Exception:
                pass


def _ensure_numa_prefetch(
    E: int, H: int, I_local: int, tp_rank: int = 0, tp_size: int = 1, ep_rank: int = 0, ep_size: int = 1
):
    ct = int(os.environ.get('KT_PREFILL_OPT_COPY_THREADS', str(COPY_THREADS)))
    numa_rank = ep_rank if ep_size > 1 else tp_rank
    numa_world = ep_size if ep_size > 1 else tp_size
    np_spec = _numa_pair_for_rank(numa_rank, numa_world)
    key = (E, H, I_local, ct, USE_NT, np_spec, tp_rank, tp_size, ep_rank, ep_size)
    if _numa_pf.get('key') == key:
        return _numa_pf

    t0 = time.perf_counter_ns()
    _cleanup_numa_prefetch()
    clib = get_copy_lib()
    n0, n1 = _resolve_numa_pair(np_spec)
    nodes = (n0, n1)
    s13_shape = (E, 2 * I_local, (H // 32) * 17)
    s2_shape = (E, H, (I_local // 32) * 17)

    bufs13, bufs2, pools = [], [], []
    for nid in nodes:
        bufs13.append(_alloc_pinned_on_node(s13_shape, nid))
        bufs2.append(_alloc_pinned_on_node(s2_shape, nid))
        cpus = _node_cpus(nid) if nid >= 0 else []
        if cpus:
            chosen = cpus[: min(ct, len(cpus))]
            arr = (ctypes.c_int * len(chosen))(*chosen)
            pools.append(clib.kt_copy_pool_create(len(chosen), arr))
        else:
            pools.append(clib.kt_copy_pool_create(ct, None))

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    _numa_pf.update(
        key=key,
        nodes=nodes,
        copy_threads=ct,
        w13=bufs13,
        w2=bufs2,
        pools=pools,
        ex=ex,
        futs={},
        next=None,
        half_e=I_local * ((H // 32) * 17),
        down_bytes=E * H * ((I_local // 32) * 17),
        E=E,
        H=H,
        I_local=I_local,
    )
    dt_ms = (time.perf_counter_ns() - t0) / 1e6
    if PROFILE:
        with _prof_lock:
            _prof_state['init_pf_ms'] += dt_ms
    logger.info(
        '[KT_PREFILL_OPT] initialized NUMA STNP prefetch rank=%d/%d (ep=%d/%d) nodes=%s copy_threads=%d use_nt=%d E=%d I_local=%d in %.1fms',
        tp_rank, tp_size, ep_rank, ep_size, nodes, ct, USE_NT, E, I_local, dt_ms,
    )
    return _numa_pf


def fill_stage_numa(
    layer_idx: int, E: int, H: int, I_local: int,
    tp_rank: int = 0, tp_size: int = 1, ep_rank: int = 0, ep_size: int = 1,
):
    from . import kt_stream_prefill as stream

    pf = _ensure_numa_prefetch(E, H, I_local, tp_rank=tp_rank, tp_size=tp_size, ep_rank=ep_rank, ep_size=ep_size)
    clib = get_copy_lib()
    t0 = time.perf_counter_ns()
    gate, up, down = stream._gguf_layer_blocks(layer_idx)
    if ep_size > 1:
        e_start = ep_rank * E
        e_end = e_start + E
        gate = gate[e_start:e_end]
        up = up[e_start:e_end]
        down = down[e_start:e_end]
        if not (gate.flags['C_CONTIGUOUS'] and up.flags['C_CONTIGUOUS'] and down.flags['C_CONTIGUOUS']):
            raise RuntimeError('EP2 GGUF shard slice is not C-contiguous')
    t1 = time.perf_counter_ns()
    par = layer_idx % 2
    if tp_size == 1:
        clib.kt_copy_pool_copy_layer(
            pf['pools'][par],
            ctypes.c_void_p(int(pf['w13'][par].data_ptr())),
            ctypes.c_void_p(int(pf['w2'][par].data_ptr())),
            ctypes.c_void_p(int(gate.ctypes.data)),
            ctypes.c_void_p(int(up.ctypes.data)),
            ctypes.c_void_p(int(down.ctypes.data)),
            pf['E'], pf['half_e'], pf['down_bytes'], USE_NT,
        )
    else:
        I_full = I_local * tp_size
        row_h_bytes = (H // 32) * 17
        dst_half_e = I_local * row_h_bytes
        src_gate_stride = I_full * row_h_bytes
        src_gate_offset = tp_rank * dst_half_e
        down_src_row = (I_full // 32) * 17
        down_dst_row = (I_local // 32) * 17
        down_src_offset = tp_rank * down_dst_row
        clib.kt_copy_pool_copy_layer_tp(
            pf['pools'][par],
            ctypes.c_void_p(int(pf['w13'][par].data_ptr())),
            ctypes.c_void_p(int(pf['w2'][par].data_ptr())),
            ctypes.c_void_p(int(gate.ctypes.data)),
            ctypes.c_void_p(int(up.ctypes.data)),
            ctypes.c_void_p(int(down.ctypes.data)),
            pf['E'],
            dst_half_e, src_gate_stride, src_gate_offset,
            E * H, down_src_row, down_dst_row, down_src_offset,
            USE_NT,
        )
    t2 = time.perf_counter_ns()
    if PROFILE:
        with _prof_lock:
            _prof_state['bg_gguf_ms'][layer_idx] = (t1 - t0) / 1e6
            _prof_state['bg_copy_ms'][layer_idx] = (t2 - t1) / 1e6
    return par


def prefetch_ensure_numa(
    layer_idx: int, num_layers: int, E: int, H: int, I_local: int,
    tp_rank: int = 0, tp_size: int = 1, ep_rank: int = 0, ep_size: int = 1,
):
    pf = _ensure_numa_prefetch(E, H, I_local, tp_rank=tp_rank, tp_size=tp_size, ep_rank=ep_rank, ep_size=ep_size)
    t0 = time.perf_counter_ns()
    if pf['next'] == layer_idx and layer_idx in pf['futs']:
        pf['futs'].pop(layer_idx).result()
    else:
        for f in pf['futs'].values():
            f.result()
        pf['futs'].clear()
        fill_stage_numa(
            layer_idx, E, H, I_local,
            tp_rank=tp_rank, tp_size=tp_size, ep_rank=ep_rank, ep_size=ep_size,
        )
    wait_ms = (time.perf_counter_ns() - t0) / 1e6
    nxt = layer_idx + 1
    if nxt < num_layers:
        pf['futs'][nxt] = pf['ex'].submit(
            fill_stage_numa, nxt, E, H, I_local, tp_rank, tp_size, ep_rank, ep_size,
        )
    pf['next'] = nxt
    if PROFILE:
        with _prof_lock:
            _prof_state['layers'].setdefault(layer_idx, {})['prefetch_wait_ms'] = wait_ms
    return layer_idx % 2


def _cleanup_numa_prefetch():
    if not _numa_pf:
        return
    ex = _numa_pf.get('ex')
    if ex is not None:
        try:
            ex.shutdown(wait=True)
        except Exception:
            pass
    if _copy_lib is not None:
        for h in _numa_pf.get('pools', ()):
            try:
                _copy_lib.kt_copy_pool_destroy(h)
            except Exception:
                pass
    _numa_pf.clear()


def _cleanup_acl_state():
    if not _state:
        return
    try:
        import acl
    except Exception:
        return
    for ev in _state.get('h2d_done', ()) + _state.get('kern_done', ()):
        try:
            acl.rt.destroy_event(ev)
        except Exception:
            pass
    h2d_stream = _state.get('h2d_stream')
    if h2d_stream is not None:
        try:
            acl.rt.destroy_stream(h2d_stream)
        except Exception:
            pass
    _state.clear()


atexit.register(_cleanup_numa_prefetch)
atexit.register(_cleanup_acl_state)


def _check_acl(err, what):
    if err:
        raise RuntimeError(f'ACL {what} failed with code {err}')


def _ensure_state(dev, E, H, I):
    key = (str(dev), E, H, I, CHUNK)
    if _state.get('key') == key:
        return _state
    import acl
    import numpy as np
    import torch

    t0 = time.perf_counter_ns()
    fp4 = np.array(_FP4, dtype=np.float32)
    b = np.arange(256, dtype=np.int64)
    lutLo = torch.from_numpy(fp4[b & 0xF].astype(np.float32)).to(dev)
    lutHi = torch.from_numpy(fp4[(b >> 4) & 0xF].astype(np.float32)).to(dev)
    lutE8 = torch.from_numpy(((b.astype(np.uint32)) << 23).view(np.float32).astype(np.float32)).to(dev)
    j = np.arange(1024, dtype=np.int64)
    scOff = torch.from_numpy(((j >> 4) * 4).astype(np.uint32)).to(dev)
    codeOff = torch.from_numpy((((j // 16) * 17 + 1 + (j % 16)) * 2).astype(np.uint32)).to(dev)
    nb_idx = np.arange(64, dtype=np.int64)
    scaleOff = torch.from_numpy(((nb_idx * 17) * 2).astype(np.uint32)).to(dev)

    max_chunk_bytes = CHUNK * max((2 * I) * ((H // 32) * 17), H * ((I // 32) * 17))
    dev_bufs = [
        torch.empty((max_chunk_bytes,), dtype=torch.uint8, device=dev),
        torch.empty((max_chunk_bytes,), dtype=torch.uint8, device=dev),
    ]
    osc13 = torch.empty((E, 2 * I), dtype=torch.float32, device=dev)
    osc2 = torch.empty((E, H), dtype=torch.float32, device=dev)

    h2d_stream = _state.get('h2d_stream')
    h2d_done = _state.get('h2d_done')
    kern_done = _state.get('kern_done')
    if h2d_stream is None:
        h2d_stream, err = acl.rt.create_stream()
        _check_acl(err, 'create_stream(h2d)')
        h2d_done, kern_done = [], []
        for _ in range(2):
            ev1, e1 = acl.rt.create_event()
            _check_acl(e1, 'create_event(h2d_done)')
            ev2, e2 = acl.rt.create_event()
            _check_acl(e2, 'create_event(kern_done)')
            h2d_done.append(ev1)
            kern_done.append(ev2)

    torch.npu.synchronize()
    _state.update(
        key=key,
        consts=(lutLo, lutHi, lutE8, scOff, codeOff, scaleOff),
        dev_bufs=dev_bufs,
        osc13=osc13,
        osc2=osc2,
        h2d_stream=h2d_stream,
        h2d_done=h2d_done,
        kern_done=kern_done,
    )
    dt_ms = (time.perf_counter_ns() - t0) / 1e6
    if PROFILE:
        with _prof_lock:
            _prof_state['init_acl_ms'] += dt_ms
    logger.info(
        '[KT_PREFILL_OPT] initialized dev=%s chunk=%d blockdim=%d I=%d pingpong_mb=%.1f in %.1fms',
        str(dev), CHUNK, BLOCKDIM, I, 2 * max_chunk_bytes / (1024 * 1024), dt_ms,
    )
    return _state


def convert_layer_async_pinned(host_b13, host_b2, slot13, slot2, H, I, dev, layer_idx: int = -1):
    """Stream pinned host_b13/host_b2 into FRACTAL_NZ slots with early Chunk-0 H2D overlap."""
    import acl
    import torch

    E = int(host_b13.shape[0])
    if host_b13.shape != (E, 2 * I, (H // 32) * 17) or host_b2.shape != (E, H, (I // 32) * 17):
        raise ValueError(f'Unexpected GGUF block shapes: {host_b13.shape}, {host_b2.shape}')
    if slot13 is None or slot2 is None:
        raise RuntimeError('KT_PREFILL_OPT requires pre-reserved FRACTAL_NZ streaming slots')
    if H not in (2048, 4096) or I not in (1024, 2048, 4096) or (2 * I) % 32 != 0 or H % 32 != 0:
        raise ValueError(f'Unsupported dimensions for fused direct-FRACTAL_NZ kernel: H={H}, I={I}')

    lib = get_lib()
    st = _ensure_state(dev, E, H, I)
    lutLo, lutHi, lutE8, scOff, codeOff, scaleOff = st['consts']
    dev_bufs = st['dev_bufs']
    h2d_stream = st['h2d_stream']
    h2d_done = st['h2d_done']
    kern_done = st['kern_done']
    osc13 = st['osc13']
    osc2 = st['osc2']

    P = lambda ptr: ctypes.c_void_p(int(ptr))
    p_lutLo = P(lutLo.data_ptr())
    p_lutHi = P(lutHi.data_ptr())
    p_lutE8 = P(lutE8.data_ptr())
    p_scOff = P(scOff.data_ptr())
    p_codeOff = P(codeOff.data_ptr())
    p_scaleOff = P(scaleOff.data_ptr())

    jobs = []
    for host, dst, osc, out_dim, in_dim in (
        (host_b13, slot13, osc13, 2 * I, H),
        (host_b2, slot2, osc2, H, I),
    ):
        host_base = int(host.data_ptr())
        dst_base = int(dst.data_ptr())
        osc_base = int(osc.data_ptr())
        row_bytes = out_dim * ((in_dim // 32) * 17)
        out_expert_bytes = in_dim * out_dim
        osc_expert_bytes = out_dim * 4
        for c in range(0, E, CHUNK):
            ec = min(CHUNK, E - c)
            jobs.append((
                host_base + c * row_bytes,
                ec * row_bytes,
                dst_base + c * out_expert_bytes,
                osc_base + c * osc_expert_bytes,
                ec, out_dim, in_dim,
            ))

    t_pre0 = time.perf_counter_ns()
    used_kern = [False, False]
    h_ptr0, nbytes0, _, _, _, _, _ = jobs[0]
    _check_acl(
        acl.rt.memcpy_async(int(dev_bufs[0].data_ptr()), nbytes0, h_ptr0, nbytes0, 1, h2d_stream),
        'memcpy_async(0)',
    )
    _check_acl(acl.rt.record_event(h2d_done[0], h2d_stream), 'record_event(h2d_done[0])')

    torch.npu.current_stream(dev).synchronize()
    t_pre1 = time.perf_counter_ns()
    compute_stream = int(torch.npu.current_stream(dev).npu_stream)

    for idx, (_, _, dst_ptr, osc_ptr, ec, out_dim, in_dim) in enumerate(jobs):
        p = idx & 1
        nxt = idx + 1
        if nxt < len(jobs):
            np_idx = nxt & 1
            nh_ptr, nnbytes, _, _, _, _, _ = jobs[nxt]
            if used_kern[np_idx]:
                _check_acl(acl.rt.stream_wait_event(h2d_stream, kern_done[np_idx]), 'h2d wait kern_done')
            _check_acl(
                acl.rt.memcpy_async(int(dev_bufs[np_idx].data_ptr()), nnbytes, nh_ptr, nnbytes, 1, h2d_stream),
                f'memcpy_async({nxt})',
            )
            _check_acl(acl.rt.record_event(h2d_done[np_idx], h2d_stream), f'record_event(h2d_done[{np_idx}])')

        _check_acl(acl.rt.stream_wait_event(compute_stream, h2d_done[p]), f'compute wait h2d_done[{p}]')
        lib.launch_mxfp4_fused_blk_nz(
            ctypes.c_void_p(compute_stream), BLOCKDIM,
            P(dev_bufs[p].data_ptr()), P(dst_ptr), P(osc_ptr),
            p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff,
            ec, out_dim, in_dim,
        )
        _check_acl(acl.rt.record_event(kern_done[p], compute_stream), f'record_event(kern_done[{p}])')
        used_kern[p] = True

    _check_acl(acl.rt.synchronize_stream(compute_stream), 'synchronize_stream(compute)')
    t_exec1 = time.perf_counter_ns()
    s13_bf16 = osc13.to(torch.bfloat16)
    s2_bf16 = osc2.to(torch.bfloat16)
    t_cast1 = time.perf_counter_ns()

    if PROFILE and layer_idx >= 0:
        with _prof_lock:
            rec = _prof_state['layers'].setdefault(layer_idx, {})
            rec['convert_pre_sync_ms'] = (t_pre1 - t_pre0) / 1e6
            rec['convert_exec_ms'] = (t_exec1 - t_pre1) / 1e6
            rec['convert_cast_ms'] = (t_cast1 - t_exec1) / 1e6

    return slot13, s13_bf16, slot2, s2_bf16


def stream_layer_weights(
    layer_idx: int, dev, tp_rank: int = 0, tp_size: int = 1, ep_rank: int = 0, ep_size: int = 1
):
    """Drop-in replacement for kt_stream_prefill._stream_layer_weights with TP2/EP2 & profiler support."""
    from . import kt_stream_prefill as stream

    if not ENABLED or not (stream._KT_MXFP4_DEPOOL and stream._KT_GGUF_DEDUP and stream._KT_BLK_KERNEL):
        return stream._stream_layer_weights(layer_idx, dev)

    E_global, H, I_local, num_layers = stream._get_cfg()
    E_local = E_global // ep_size if ep_size > 1 else E_global
    slot13, slot2 = stream._SLOT.get('w13'), stream._SLOT.get('w2')
    if slot13 is None or slot2 is None:
        return stream._stream_layer_weights(layer_idx, dev)

    if layer_idx == 0 and PROFILE:
        reset_profile_request()

    if stream._KT_PREFETCH:
        par = prefetch_ensure_numa(
            layer_idx, num_layers, E_local, H, I_local,
            tp_rank=tp_rank, tp_size=tp_size, ep_rank=ep_rank, ep_size=ep_size,
        )
    else:
        t0 = time.perf_counter_ns()
        par = fill_stage_numa(
            layer_idx, E_local, H, I_local,
            tp_rank=tp_rank, tp_size=tp_size, ep_rank=ep_rank, ep_size=ep_size,
        )
        if PROFILE:
            with _prof_lock:
                _prof_state['layers'].setdefault(layer_idx, {})['prefetch_wait_ms'] = (time.perf_counter_ns() - t0) / 1e6

    pf = _numa_pf
    return convert_layer_async_pinned(
        pf['w13'][par], pf['w2'][par], slot13, slot2, H, I_local, dev, layer_idx=layer_idx,
    )

# SPDX-License-Identifier: Apache-2.0
"""Optimized streaming prefill: fused direct-transpose AscendC kernel + async chunked H2D pipeline.

Inert when KT_PREFILL_OPT != '1'.
Replaces _stream_layer_weights on the active GGUF-dedup depool blk-kernel path:
  1. Uses a dedicated raw ACL H2D stream with 2 ping-pong chunk buffers (32 experts/chunk)
     so 15/16 chunks of H2D overlap AscendC compute seamlessly across w13 -> w2.
  2. Launches mxfp4_fused_blk_nd_t directly into the pre-reserved ND streaming slots
     (slot13, slot2), eliminating PyTorch cat/fp16/transpose/format_cast/copy_ and
     all per-chunk host syncs under TASK_QUEUE_ENABLE=1.
  3. Saves ~2.8 GiB peak HBM by never allocating full-layer blk13/blk2 device copies.
"""
import ctypes
import logging
import os
from pathlib import Path
import subprocess
import threading

import numpy as np

logger = logging.getLogger(__name__)
ENABLED = os.environ.get('KT_PREFILL_OPT') == '1'
CHUNK = int(os.environ.get('KT_PREFILL_OPT_CHUNK', '16'))
BLOCKDIM = int(os.environ.get('KT_PREFILL_OPT_BLOCKDIM', '40'))
_FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)

_lib = None
_lib_lock = threading.Lock()
_state = {}


def _cann_home():
    return os.environ.get('ASCEND_TOOLKIT_HOME', '/usr/local/Ascend/ascend-toolkit/latest')


def _src_path():
    override = os.environ.get('KT_PREFILL_OPT_SRC')
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / 'mxfp4_fused_fast.cpp'


def _so_path():
    base = Path(os.environ.get('KT_MXFP4_SO_DIR', '/experiment/mxfp4-kernel'))
    base.mkdir(parents=True, exist_ok=True)
    return base / 'libmxfp4fast.so'


def _build(src: Path, so: Path):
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
        'bisheng',
        '-x', 'asc',
        '--cce-aicore-arch=dav-c220',
        '-O2',
        '-std=c++17',
        '-fPIC',
        '-shared',
        *[f'-I{p}' for p in inc],
        str(src),
        '-o', str(so),
        f'-L{cann}/aarch64-linux/lib64',
        '-lruntime',
        '-lascendcl',
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f'bisheng failed to build {src.name} (exit {proc.returncode}): '
            f'{proc.stderr.decode("utf-8", "replace")[-2000:]}'
        )


def get_lib():
    global _lib
    if _lib is not None:
        return _lib
    with _lib_lock:
        if _lib is None:
            src = _src_path()
            so = _so_path()
            if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
                _build(src, so)
            lib = ctypes.CDLL(str(so))
            lib.launch_mxfp4_fused_blk_nz.restype = None
            lib.launch_mxfp4_fused_blk_nz.argtypes = (
                [ctypes.c_void_p, ctypes.c_uint32]
                + [ctypes.c_void_p] * 9
                + [ctypes.c_uint32] * 3
            )
            _lib = lib
    return _lib


def _check_acl(err, what):
    if err:
        raise RuntimeError(f'ACL {what} failed with code {err}')


def _ensure_state(dev, E, H, I):
    key = (str(dev), E, H, I, CHUNK)
    if _state.get('key') == key:
        return _state
    import acl
    import torch

    b = np.arange(256, dtype=np.int64)
    lutLo = torch.from_numpy(_FP4[b & 0xF].astype(np.float32)).to(dev)
    lutHi = torch.from_numpy(_FP4[(b >> 4) & 0xF].astype(np.float32)).to(dev)
    lutE8 = torch.from_numpy(((b.astype(np.uint32)) << 23).view(np.float32).astype(np.float32)).to(dev)
    j = np.arange(1024, dtype=np.int64)
    scOff = torch.from_numpy(((j >> 4) * 4).astype(np.uint32)).to(dev)
    codeOff = torch.from_numpy((((j // 16) * 17 + 1 + (j % 16)) * 2).astype(np.uint32)).to(dev)
    nb_idx = np.arange(64, dtype=np.int64)
    scaleOff = torch.from_numpy(((nb_idx * 17) * 2).astype(np.uint32)).to(dev)

    # Max chunk bytes: w13 chunk [CHUNK, 2*I, (H//32)*17]
    max_chunk_bytes = CHUNK * (2 * I) * ((H // 32) * 17)
    dev_bufs = [
        torch.empty((max_chunk_bytes,), dtype=torch.uint8, device=dev),
        torch.empty((max_chunk_bytes,), dtype=torch.uint8, device=dev),
    ]
    osc13 = torch.empty((E, 2 * I), dtype=torch.float32, device=dev)
    osc2 = torch.empty((E, H), dtype=torch.float32, device=dev)

    h2d_stream, err = acl.rt.create_stream()
    _check_acl(err, 'create_stream(h2d)')
    h2d_done = []
    kern_done = []
    for _ in range(2):
        ev1, e1 = acl.rt.create_event()
        _check_acl(e1, 'create_event(h2d_done)')
        ev2, e2 = acl.rt.create_event()
        _check_acl(e2, 'create_event(kern_done)')
        h2d_done.append(ev1)
        kern_done.append(ev2)

    torch.npu.synchronize()
    _state.clear()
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
    logger.info(
        '[KT_PREFILL_OPT] initialized chunk=%d blockdim=%d pingpong_mb=%.1f',
        CHUNK,
        BLOCKDIM,
        2 * max_chunk_bytes / (1024 * 1024),
    )
    return _state


def convert_layer_async_pinned(host_b13, host_b2, slot13, slot2, H, I, dev):
    """Stream host_b13 [E,2I,nbH*17] and host_b2 [E,H,nbI*17] (pinned uint8) into ND slots."""
    import acl
    import torch

    E = int(host_b13.shape[0])
    if host_b13.shape != (E, 2 * I, (H // 32) * 17) or host_b2.shape != (E, H, (I // 32) * 17):
        raise ValueError(f'Unexpected GGUF block shapes: {host_b13.shape}, {host_b2.shape}')
    if slot13 is None or slot2 is None:
        raise RuntimeError('KT_PREFILL_OPT requires pre-reserved FRACTAL_NZ streaming slots')
    if H % 2048 != 0 or I % 2048 != 0 or H > 4096 or I > 4096 or (2 * I) % 32 != 0 or H % 32 != 0:
        raise ValueError(f'Unsupported dimensions for v3 fused direct-FRACTAL_NZ kernel: H={H}, I={I}')

    lib = get_lib()
    st = _ensure_state(dev, E, H, I)
    lutLo, lutHi, lutE8, scOff, codeOff, scaleOff = st['consts']
    dev_bufs = st['dev_bufs']
    h2d_stream = st['h2d_stream']
    h2d_done = st['h2d_done']
    kern_done = st['kern_done']
    osc13 = st['osc13']
    osc2 = st['osc2']

    # Flush PyTorch task queue so previous layer's GMM / resident gather finishes reading slot13/slot2
    # before raw ACL kernels overwrite them.
    torch.npu.current_stream(dev).synchronize()
    compute_stream = int(torch.npu.current_stream(dev).npu_stream)

    P = lambda ptr: ctypes.c_void_p(int(ptr))
    p_lutLo = P(lutLo.data_ptr())
    p_lutHi = P(lutHi.data_ptr())
    p_lutE8 = P(lutE8.data_ptr())
    p_scOff = P(scOff.data_ptr())
    p_codeOff = P(codeOff.data_ptr())
    p_scaleOff = P(scaleOff.data_ptr())

    # Build unified 16-chunk job list (w13 chunks followed immediately by w2 chunks) so H2D
    # overlaps continuously across the w13 -> w2 boundary with zero bubble.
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
                ec,
                out_dim,
                in_dim,
            ))

    # Kick off job 0 H2D immediately.
    used_kern = [False, False]
    h_ptr0, nbytes0, _, _, _, _, _ = jobs[0]
    _check_acl(
        acl.rt.memcpy_async(int(dev_bufs[0].data_ptr()), nbytes0, h_ptr0, nbytes0, 1, h2d_stream),
        'memcpy_async(0)',
    )
    _check_acl(acl.rt.record_event(h2d_done[0], h2d_stream), 'record_event(h2d_done[0])')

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
            ctypes.c_void_p(compute_stream),
            BLOCKDIM,
            P(dev_bufs[p].data_ptr()),
            P(dst_ptr),
            P(osc_ptr),
            p_lutLo,
            p_lutHi,
            p_lutE8,
            p_scOff,
            p_codeOff,
            p_scaleOff,
            ec,
            out_dim,
            in_dim,
        )
        _check_acl(acl.rt.record_event(kern_done[p], compute_stream), f'record_event(kern_done[{p}])')
        used_kern[p] = True

    # One sync per layer so PyTorch's task queue sees completed slot13, slot2, osc13, osc2.
    _check_acl(acl.rt.synchronize_stream(compute_stream), 'synchronize_stream(compute)')
    s13b = osc13.to(torch.bfloat16)
    s2b = osc2.to(torch.bfloat16)
    return slot13, s13b, slot2, s2b


def stream_layer_weights(layer_idx: int, dev):
    """Drop-in replacement for kt_stream_prefill._stream_layer_weights when KT_PREFILL_OPT=1."""
    from . import kt_stream_prefill as stream

    if not ENABLED or not (stream._KT_MXFP4_DEPOOL and stream._KT_GGUF_DEDUP and stream._KT_BLK_KERNEL):
        return stream._stream_layer_weights(layer_idx, dev)

    E, H, I, num_layers = stream._get_cfg()
    slot13, slot2 = stream._SLOT.get('w13'), stream._SLOT.get('w2')
    if slot13 is None or slot2 is None:
        return stream._stream_layer_weights(layer_idx, dev)

    if stream._KT_PREFETCH:
        par = stream._prefetch_ensure(layer_idx, num_layers)
    else:
        stream._fill_stage(layer_idx)
        par = layer_idx % 2

    return convert_layer_async_pinned(
        stream._MX_PP['w13'][par],
        stream._MX_PP['w2'][par],
        slot13,
        slot2,
        H,
        I,
        dev,
    )

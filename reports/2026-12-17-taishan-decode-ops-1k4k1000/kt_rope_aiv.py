"""Pure AIV Ascend C runtime bridge for Fused Q-RmsNorm + Interleaved Partial RoPE (TP1 H=64 & TP2 H=32)."""
import ctypes
import logging
import os
from pathlib import Path
import threading

import torch

logger = logging.getLogger(__name__)
ENABLED = os.environ.get('KT_FUSED_QNORM_ROPE_AIV', '0') == '1'
_LIB = None
_LOCK = threading.Lock()
_AUDIT_SHAPES = set()


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        so = Path(os.environ.get('KT_ROPE_AIV_SO', '/experiment/libfused_qnorm_rope_aiv_tp2.so'))
        if not so.is_file():
            raise FileNotFoundError(f'Missing {so}')
        lib = ctypes.CDLL(str(so))
        argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
        ]
        lib.launch_fused_qnorm_partial_rope_aiv.argtypes = argtypes
        if hasattr(lib, 'launch_fused_qnorm_partial_rope_aiv_h32'):
            lib.launch_fused_qnorm_partial_rope_aiv_h32.argtypes = argtypes
        _LIB = lib
        return _LIB


def try_fused_qnorm_partial_rope_aiv(
    q: torch.Tensor,
    kv: torch.Tensor,
    cos4: torch.Tensor,
    sin4: torch.Tensor,
    eps: float,
    qk_nope_dim: int,
) -> bool:
    if not ENABLED:
        return False
    if (
        qk_nope_dim != 448
        or q.ndim != 3
        or q.shape[0] < 1
        or q.shape[0] > 12
        or q.shape[1] not in (32, 64)
        or q.shape[2] != 512
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or cos4.dtype != torch.bfloat16
        or sin4.dtype != torch.bfloat16
        or cos4.shape[-1] != 64
        or not cos4.is_contiguous()
        or not sin4.is_contiguous()
    ):
        return False
    has_kv = 0
    kv_ptr = 0
    if kv is not None:
        if kv.dtype != torch.bfloat16 or kv.shape[-1] != 512 or not kv.is_contiguous():
            return False
        has_kv = 1
        kv_ptr = kv.data_ptr()
    lib = _load_lib()
    H = int(q.shape[1])
    if H == 32:
        if not hasattr(lib, 'launch_fused_qnorm_partial_rope_aiv_h32'):
            return False
        fn = lib.launch_fused_qnorm_partial_rope_aiv_h32
    else:
        fn = lib.launch_fused_qnorm_partial_rope_aiv
    st = torch.npu.current_stream(q.device).npu_stream
    fn(
        st, q.data_ptr(), kv_ptr, cos4.data_ptr(), sin4.data_ptr(),
        int(q.shape[0]), has_kv, float(eps),
    )
    sig = (int(q.shape[0]), H, has_kv)
    if sig not in _AUDIT_SHAPES:
        _AUDIT_SHAPES.add(sig)
        logger.info('[KT_FUSED_QNORM_ROPE_AIV AUDIT] active=True M=%d H=%d has_kv=%d', q.shape[0], H, has_kv)
    return True


def try_partial_rope_64h_aiv(
    x: torch.Tensor,
    cos4: torch.Tensor,
    sin4: torch.Tensor,
    qk_nope_dim: int,
) -> bool:
    return False

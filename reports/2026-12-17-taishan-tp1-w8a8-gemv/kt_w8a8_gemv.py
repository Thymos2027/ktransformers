"""NPUGraph-safe runtime bridge for Cut #3:
  Supports BOTH:
    - KT_W8A8_NZ_GEMV_MODE=mix    (Single-Launch Fused MIX_AIC_1_2 Cube V6)
    - KT_W8A8_NZ_GEMV_MODE=3stage (3-Stage Pure 20-AIC Cube V2 @ 1,334 GB/s + Pure AIV)
"""
import ctypes
import logging
import os
from pathlib import Path
import threading

import torch
import torch_npu

logger = logging.getLogger(__name__)
ENABLED = os.environ.get('KT_W8A8_NZ_GEMV', '0') == '1'
MODE = os.environ.get('KT_W8A8_NZ_GEMV_MODE', 'mix')
MAX_M = int(os.environ.get('KT_W8A8_NZ_GEMV_MAX_M', '1'))
_LIB = None
_LOCK = threading.Lock()
_WS = {}
_AUDIT_SHAPES = set()
_SKIP_LOGGED = set()


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        default_so = '/experiment/libw8a8_nz_gemv_cube_mix.so' if MODE == 'mix' else '/experiment/libw8a8_nz_gemv_cube.so'
        so = Path(os.environ.get('KT_W8A8_GEMV_SO', default_so))
        if not so.is_file():
            raise FileNotFoundError(f'Missing {so}')
        lib = ctypes.CDLL(str(so))
        fn_name = 'launch_w8a8_nz_gemv_cube_mix' if MODE == 'mix' else 'launch_w8a8_nz_gemv_cube_3stage'
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        _LIB = fn
        return _LIB


def _get_ws(device: torch.device):
    key = device.index if device.index is not None else 0
    ws = _WS.get(key)
    if ws is not None:
        return ws
    with _LOCK:
        ws = _WS.get(key)
        if ws is not None:
            return ws
        ws_x = torch.zeros((16 * 8192,), device=device, dtype=torch.int8)
        ws_xsc = torch.empty((16 * 8,), device=device, dtype=torch.float32)
        ws_c = torch.empty((16, 32768), device=device, dtype=torch.int32)
        ws = (ws_x, ws_xsc, ws_c)
        _WS[key] = ws
        return ws


def _log_skip(reason: str, x, weight, weight_scale):
    sig = (reason, tuple(x.shape) if hasattr(x, 'shape') else None, tuple(weight.shape))
    if sig not in _SKIP_LOGGED:
        _SKIP_LOGGED.add(sig)
        logger.info('[KT_W8A8_NZ_GEMV SKIP] reason=%s x=%s w=%s w_fmt=%s sc_dtype=%s',
                    reason, tuple(x.shape) if hasattr(x, 'shape') else type(x).__name__,
                    tuple(weight.shape), torch_npu.get_npu_format(weight), weight_scale.dtype)


def try_w8a8_nz_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias=None,
):
    if not ENABLED or bias is not None or isinstance(x, tuple):
        return None
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        _log_skip('x_bad', x, weight, weight_scale)
        return None
    M, K = int(x.shape[0]), int(x.shape[1])
    if M < 1 or M > MAX_M:
        return None
    if weight.ndim != 2 or weight.dtype != torch.int8 or int(weight.shape[0]) != K:
        _log_skip('w_bad', x, weight, weight_scale)
        return None
    N = int(weight.shape[1])
    if K not in (1024, 2048, 4096, 8192) or (N & 31) != 0 or N < 640 or N > 32768:
        _log_skip('shape_unsupported', x, weight, weight_scale)
        return None
    if torch_npu.get_npu_format(weight) != 29:
        _log_skip('not_fractal_nz', x, weight, weight_scale)
        return None
    if weight_scale.dtype != torch.float32:
        # Handle BF16/FP16 weight_scale lazily? Skip safely and log.
        _log_skip('wscale_not_fp32', x, weight, weight_scale)
        return None
    if not weight_scale.is_contiguous():
        weight_scale = weight_scale.contiguous()

    fn = _load_lib()
    ws_x, ws_xsc, ws_c = _get_ws(x.device)
    out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    st = torch.npu.current_stream(x.device).npu_stream
    fn(
        st,
        x.data_ptr(),
        weight.data_ptr(),
        weight_scale.data_ptr(),
        out.data_ptr(),
        ws_x.data_ptr(),
        ws_xsc.data_ptr(),
        ws_c.data_ptr(),
        M,
        K,
        N,
    )
    sig = (MODE, M, K, N)
    if sig not in _AUDIT_SHAPES:
        _AUDIT_SHAPES.add(sig)
        logger.info('[KT_W8A8_NZ_GEMV AUDIT] active=True mode=%s shape=%dx%d->%d', MODE, M, K, N)
    return out

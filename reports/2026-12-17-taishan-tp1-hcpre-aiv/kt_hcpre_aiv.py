"""Pure AIV Ascend C HcPre runtime bridge for SGLang DeepSeek-V4 (NPUGraph-safe)."""
import ctypes
import logging
import os
from pathlib import Path
import threading

import torch

logger = logging.getLogger(__name__)
ENABLED = os.environ.get('KT_HCPRE_AIV', '0') == '1'
_LIB = None
_LOCK = threading.Lock()
_WS_BY_DEV = {}
_AUDIT_LOGGED = False


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        so = Path(os.environ.get('KT_HCPRE_AIV_SO', '/experiment/libhc_pre_aiv.so'))
        if not so.is_file():
            raise FileNotFoundError(f'Missing {so}')
        lib = ctypes.CDLL(str(so))
        lib.launch_hc_pre_aiv.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
        ]
        _LIB = lib
        return _LIB


def _get_ws(device):
    key = str(device)
    ws = _WS_BY_DEV.get(key)
    if ws is None:
        # 8 * 32 * 40 floats (~40 KB), static persistent pointer safe across NPUGraph capture/replay
        ws = torch.empty((8 * 32 * 40,), dtype=torch.float32, device=device)
        _WS_BY_DEV[key] = ws
    return ws


def try_hc_pre_aiv(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    hc_sinkhorn_iters: int,
    rms_norm_eps: float,
    hc_eps: float,
):
    global _AUDIT_LOGGED
    if not ENABLED:
        return None
    if (
        x.ndim != 3
        or hc_mult != 4
        or x.shape[1] != 4
        or x.shape[2] != 4096
        or x.shape[0] < 1
        or x.shape[0] > 8
        or x.dtype != torch.bfloat16
        or hc_fn.dtype != torch.float32
        or hc_scale.dtype != torch.float32
        or hc_base.dtype != torch.float32
    ):
        return None

    x_c = x if x.is_contiguous() else x.contiguous()
    fn_c = hc_fn if hc_fn.is_contiguous() else hc_fn.contiguous()
    sc_c = hc_scale if hc_scale.is_contiguous() else hc_scale.contiguous()
    bs_c = hc_base if hc_base.is_contiguous() else hc_base.contiguous()

    M = int(x_c.shape[0])
    y = torch.empty((M, 4096), dtype=torch.bfloat16, device=x_c.device)
    post = torch.empty((M, 4), dtype=torch.float32, device=x_c.device)
    comb = torch.empty((M, 4, 4), dtype=torch.float32, device=x_c.device)
    ws = _get_ws(x_c.device)

    lib = _load_lib()
    stream = torch.npu.current_stream(x_c.device).npu_stream
    lib.launch_hc_pre_aiv(
        stream,
        x_c.data_ptr(), fn_c.data_ptr(), sc_c.data_ptr(), bs_c.data_ptr(),
        ws.data_ptr(), y.data_ptr(), post.data_ptr(), comb.data_ptr(),
        M, int(hc_sinkhorn_iters), float(rms_norm_eps), float(hc_eps),
    )
    if not _AUDIT_LOGGED:
        _AUDIT_LOGGED = True
        logger.info('[KT_HCPRE_AIV AUDIT] active=True M=%d iters=%d', M, hc_sinkhorn_iters)
    return y, post, comb, False

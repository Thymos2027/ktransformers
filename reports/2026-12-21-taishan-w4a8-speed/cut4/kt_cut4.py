"""Runtime bridges for Cut #4A (Pure 20-AIC BF16 Cube qkv_a GEMV) and Cut #4B (Fused Mask Routing AIV)."""
import ctypes
import logging
import os
from pathlib import Path
import threading
import torch

logger = logging.getLogger(__name__)
ENABLED_4A = os.environ.get("KT_BF16_QKV_CUBE", "0") == "1"
MAX_M_4A = int(os.environ.get("KT_BF16_QKV_CUBE_MAX_M", "12"))
ENABLED_4B = os.environ.get("KT_FUSED_MASK_ROUTE_AIV", "0") == "1"

_LIB_4A = None
_LIB_4B = None
_LOCK = threading.Lock()
_AUDIT_4A = set()
_AUDIT_4B = set()


def _load_4a():
    global _LIB_4A
    if _LIB_4A is not None:
        return _LIB_4A
    with _LOCK:
        if _LIB_4A is not None:
            return _LIB_4A
        so = Path(os.environ.get("KT_BF16_CUBE_SO", "/experiment/cut4/libbf16_qkv_cube.so"))
        if not so.is_file():
            raise FileNotFoundError(f"Missing {so}")
        lib = ctypes.CDLL(str(so))
        lib.launch_bf16_cube_gemv.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 3
        lib.launch_bf16_cube_gemv.restype = None
        _LIB_4A = lib
        return _LIB_4A


def _load_4b():
    global _LIB_4B
    if _LIB_4B is not None:
        return _LIB_4B
    with _LOCK:
        if _LIB_4B is not None:
            return _LIB_4B
        so = Path(os.environ.get("KT_MASK_ROUTE_SO", "/experiment/cut4/libfused_mask_route_aiv.so"))
        if not so.is_file():
            raise FileNotFoundError(f"Missing {so}")
        lib = ctypes.CDLL(str(so))
        for fn in (
            "launch_fused_mask_routing_bf16",
            "launch_fused_mask_routing_f32",
            "launch_fmr_i32_l32_w16",
            "launch_fmr_i32_l32_w32",
            "launch_fmr_i32_l64_w16",
            "launch_fmr_i32_l64_w32",
            "launch_fmr_i64_l64_w16",
            "launch_fmr_i64_l64_w32",
        ):
            if hasattr(lib, fn):
                f = getattr(lib, fn)
                f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_uint32, ctypes.c_uint32]
                f.restype = None
        _LIB_4B = lib
        return _LIB_4B


def pack_bf16_weight_cube(w_nk: torch.Tensor) -> torch.Tensor:
    N, K = w_nk.shape
    return w_nk.reshape(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).contiguous()


def try_bf16_qkv_cube(layer: torch.nn.Module, x, bias=None):
    if not ENABLED_4A or bias is not None:
        return None
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16:
        return None
    w = getattr(layer, "weight", None)
    if w is None or w.ndim != 2 or w.dtype != torch.bfloat16:
        return None
    N, wK = int(w.shape[0]), int(w.shape[1])
    if wK != 4096 or N != 1536:
        return None

    # Pre-pack on the very first eager call (including startup profile/prefill) BEFORE NPUGraph capture!
    w_cube = getattr(layer, "_kt_bf16_cube_w", None)
    if w_cube is None:
        if torch.npu.is_current_stream_capturing():
            return None
        w_cube = pack_bf16_weight_cube(w.data)
        layer._kt_bf16_cube_w = w_cube

    if not x.is_contiguous():
        return None
    M, K = int(x.shape[0]), int(x.shape[1])
    if M == 0 or M > MAX_M_4A or K != 4096:
        return None

    lib = _load_4a()
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    st = ctypes.c_void_p(int(torch.npu.current_stream(x.device).npu_stream))
    lib.launch_bf16_cube_gemv(
        st,
        ctypes.c_void_p(int(x.data_ptr())),
        ctypes.c_void_p(int(w_cube.data_ptr())),
        ctypes.c_void_p(int(y.data_ptr())),
        M, K, N,
    )
    key = (M, K, N)
    if key not in _AUDIT_4A:
        _AUDIT_4A.add(key)
        logger.warning("[KT_CUT4A_BF16_CUBE AUDIT] active=True shape=%dx%d->%d", M, K, N)
    return y


def try_fused_mask_route_aiv(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gpu_experts_mask: torch.Tensor,
    logical_to_gpu_index: torch.Tensor,
):
    if not ENABLED_4B:
        return None
    N = int(topk_ids.numel())
    E = int(gpu_experts_mask.numel())
    if N == 0 or N > 1024 or E == 0 or E > 512:
        return None
    if (
        topk_ids.dtype not in (torch.int32, torch.int64)
        or gpu_experts_mask.dtype != torch.bool
        or logical_to_gpu_index.dtype not in (torch.int32, torch.int64)
        or topk_weights.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return None
    if gpu_experts_mask.device != topk_ids.device or logical_to_gpu_index.device != topk_ids.device:
        return None
    if not (topk_ids.is_contiguous() and topk_weights.is_contiguous() and gpu_experts_mask.is_contiguous() and logical_to_gpu_index.is_contiguous()):
        return None

    id_tag = "i32" if topk_ids.dtype == torch.int32 else "i64"
    lut_tag = "l32" if logical_to_gpu_index.dtype == torch.int32 else "l64"
    w_tag = "w32" if topk_weights.dtype == torch.float32 else "w16"
    fn_name = f"launch_fmr_{id_tag}_{lut_tag}_{w_tag}"
    lib = _load_4b()
    if not hasattr(lib, fn_name):
        return None
    safe_ids = torch.empty_like(topk_ids)
    safe_weights = torch.empty_like(topk_weights)
    st = ctypes.c_void_p(int(torch.npu.current_stream(topk_ids.device).npu_stream))
    getattr(lib, fn_name)(
        st,
        ctypes.c_void_p(int(topk_ids.data_ptr())),
        ctypes.c_void_p(int(topk_weights.data_ptr())),
        ctypes.c_void_p(int(gpu_experts_mask.data_ptr())),
        ctypes.c_void_p(int(logical_to_gpu_index.data_ptr())),
        ctypes.c_void_p(int(safe_ids.data_ptr())),
        ctypes.c_void_p(int(safe_weights.data_ptr())),
        N, E,
    )
    key = (N, E, id_tag, lut_tag, w_tag)
    if key not in _AUDIT_4B:
        _AUDIT_4B.add(key)
        logger.warning("[KT_CUT4B_MASK_ROUTE AUDIT] active=True fn=%s N=%d E=%d", fn_name, N, E)
    return safe_ids, safe_weights

# SPDX-License-Identifier: Apache-2.0
"""4-bit Resident Expert Support for KT Hybrid MoE on Ascend NPU (TP=1 / TP=2).

Provides two opt-in resident-expert modes gated by ``KT_RESIDENT_4BIT_MODE``:

- ``off`` (default):
    No-op; original W8A8 resident-expert path runs unchanged.
- ``w4a8`` (Scheme 1 鈥?Hardware W4A8 INT4):
    Allocates half-size INT4-packed weights on NPU directly in ``create_weights``
    (preventing 8-bit OOM when K >= 128 on 64 GiB 910B4 cards), skips incoming W8A8
    safetensors expert shards, quantizes the K resident experts from the native
    per-layer MXFP4 GGUF (per-channel or per-group, minmax or MSE-clipped) with
    exact ModelSlim ``scale_bias = 8 * sum_k(w_int4 * eff_scale)``, and executes
    through SGLang's native ``NPUW4A8Int8MoEMethod`` (hardware ``npu_grouped_matmul``).
- ``mxfp4`` (Scheme 2 鈥?Native MXFP4 Resident + Active-Only AscendC Dequant):
    Stores the K resident experts per layer on NPU HBM in raw GGUF ``block_mxfp4``
    format (zero secondary quantization loss), allocates ONE process-wide shared
    ``FRACTAL_NZ`` INT8 scratch layer reused across all 43 layers (~1.51 GiB/card
    for K=128), and launches ``libmxfp4active.so`` filtered by device-side
    ``dispatch_output.expert_tokens`` so only active experts (<= 6 at bs=1) are
    dequantized on the fly before calling the existing W8A8 ``AscendMoeRunner``.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

_FP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_E8M0_LUT = ((np.arange(256, dtype=np.uint32)) << 23).view(np.float32)
_ACL_FORMAT_FRACTAL_NZ = 29

_ACTIVE_LIB = None
_ACTIVE_LIB_LOCK = threading.Lock()
_MXFP4_CONSTS: Dict[str, Tuple[torch.Tensor, ...]] = {}
_MXFP4_SCRATCH: Dict[Tuple[str, int, int, int], Dict[str, torch.Tensor]] = {}
_AUDIT_LOGGED: set = set()


def get_resident_4bit_mode() -> str:
    mode = os.environ.get("KT_RESIDENT_4BIT_MODE", "off").strip().lower()
    if mode in ("", "0", "off", "false", "none", "w8a8"):
        return "off"
    if mode not in ("w4a8", "mxfp4"):
        raise ValueError(
            f"Unsupported KT_RESIDENT_4BIT_MODE={mode!r}; expected 'off', 'w4a8', or 'mxfp4'"
        )
    return mode


def is_resident_4bit_enabled() -> bool:
    return get_resident_4bit_mode() != "off"


def get_w4a8_group_size() -> int:
    return int(os.environ.get("KT_W4A8_GROUP_SIZE", "0") or "0")


def get_w4a8_group_sizes() -> Tuple[int, int]:
    g_def = get_w4a8_group_size()
    g13 = int(os.environ.get("KT_W4A8_W13_GROUP_SIZE", str(g_def)) or str(g_def))
    g2 = int(os.environ.get("KT_W4A8_W2_GROUP_SIZE", str(g_def)) or str(g_def))
    return g13, g2


def get_w4a8_quant_mode() -> str:
    mode = os.environ.get("KT_W4A8_QUANT_MODE", "ssz").strip().lower()
    if mode not in ("minmax", "mse", "ssz"):
        raise ValueError(f"Unsupported KT_W4A8_QUANT_MODE={mode!r}; expected 'minmax', 'mse', or 'ssz'")
    return mode


def get_w4a8_qmax() -> int:
    qmax = int(os.environ.get("KT_W4A8_QMAX", "7") or "7")
    if qmax not in (7, 8):
        raise ValueError(f"Unsupported KT_W4A8_QMAX={qmax}; expected 7 or 8")
    return qmax


def _use_bf16_scale() -> bool:
    return os.environ.get("KT_MXFP4_BF16_SCALE", "1").strip() != "0"


def _active_blockdim() -> int:
    return int(os.environ.get("KT_MXFP4_ACTIVE_BLOCKDIM", "40") or "40")


def _active_so_path() -> Path:
    override = os.environ.get("KT_MXFP4_ACTIVE_SO", "").strip()
    if override:
        return Path(override)
    so_dir = Path(os.environ.get("KT_MXFP4_SO_DIR", "/experiment/mxfp4-kernel"))
    return so_dir / "libmxfp4active.so"


def get_active_mxfp4_lib():
    global _ACTIVE_LIB
    if _ACTIVE_LIB is not None:
        return _ACTIVE_LIB
    with _ACTIVE_LIB_LOCK:
        if _ACTIVE_LIB is None:
            so = _active_so_path()
            if not so.is_file():
                raise FileNotFoundError(
                    f"Missing compiled active MXFP4 kernel {so}. "
                    "Build mxfp4_fused_active.cpp with bisheng first."
                )
            lib = ctypes.CDLL(str(so))
            sig = (
                [ctypes.c_void_p, ctypes.c_uint32]
                + [ctypes.c_void_p] * 10
                + [ctypes.c_uint32] * 4
            )
            lib.launch_mxfp4_active_blk_nz.restype = None
            lib.launch_mxfp4_active_blk_nz.argtypes = sig
            lib.launch_mxfp4_active_blk_nz_bf16.restype = None
            lib.launch_mxfp4_active_blk_nz_bf16.argtypes = sig
            _ACTIVE_LIB = lib
    return _ACTIVE_LIB


def _ensure_mxfp4_consts(device: torch.device) -> Tuple[torch.Tensor, ...]:
    key = str(device)
    consts = _MXFP4_CONSTS.get(key)
    if consts is not None:
        return consts
    b = np.arange(256, dtype=np.int64)
    lutLo = torch.from_numpy(_FP4_LUT[b & 0xF].copy()).to(device)
    lutHi = torch.from_numpy(_FP4_LUT[(b >> 4) & 0xF].copy()).to(device)
    lutE8 = torch.from_numpy(_E8M0_LUT.copy()).to(device)
    j = np.arange(1024, dtype=np.int64)
    scOff = torch.from_numpy(((j >> 4) * 4).astype(np.uint32)).to(device)
    codeOff = torch.from_numpy((((j // 16) * 17 + 1 + (j % 16)) * 2).astype(np.uint32)).to(device)
    nb_idx = np.arange(64, dtype=np.int64)
    scaleOff = torch.from_numpy(((nb_idx * 17) * 2).astype(np.uint32)).to(device)
    consts = (lutLo, lutHi, lutE8, scOff, codeOff, scaleOff)
    _MXFP4_CONSTS[key] = consts
    return consts


def _ensure_mxfp4_scratch(
    device: torch.device, K: int, H: int, I_local: int
) -> Dict[str, torch.Tensor]:
    key = (str(device), K, H, I_local)
    scratch = _MXFP4_SCRATCH.get(key)
    if scratch is not None:
        return scratch
    import torch_npu

    # Allocate ONE process-wide FRACTAL_NZ scratch layer reused across all 43 layers.
    # For K=128, TP=2 (H=4096, I_local=1024): w13 = 1.00 GiB, w2 = 0.50 GiB (~1.51 GiB total).
    w13_nz = torch_npu.npu_format_cast(
        torch.empty((K, H, 2 * I_local), dtype=torch.int8, device=device),
        _ACL_FORMAT_FRACTAL_NZ,
    )
    w2_nz = torch_npu.npu_format_cast(
        torch.empty((K, I_local, H), dtype=torch.int8, device=device),
        _ACL_FORMAT_FRACTAL_NZ,
    )
    s13_bf16 = torch.empty((K, 2 * I_local), dtype=torch.bfloat16, device=device)
    s2_bf16 = torch.empty((K, H), dtype=torch.bfloat16, device=device)
    scratch = {
        "w13_nz": w13_nz,
        "w2_nz": w2_nz,
        "s13_bf16": s13_bf16,
        "s2_bf16": s2_bf16,
    }
    if not _use_bf16_scale():
        scratch["s13_f32"] = torch.empty((K, 2 * I_local), dtype=torch.float32, device=device)
        scratch["s2_f32"] = torch.empty((K, H), dtype=torch.float32, device=device)
    _MXFP4_SCRATCH[key] = scratch
    logger.warning(
        "[KT_RESIDENT_4BIT] allocated shared MXFP4->NZ scratch dev=%s K=%d H=%d I_local=%d "
        "bf16_scale=%s bytes=%.2f GiB",
        device,
        K,
        H,
        I_local,
        _use_bf16_scale(),
        (w13_nz.numel() + w2_nz.numel() + s13_bf16.numel() * 2 + s2_bf16.numel() * 2) / (1024**3),
    )
    return scratch


# ---------------------------------------------------------------------------
# Pure CPU/NumPy MXFP4 decoder & W4A8 INT4 quantizer / packer
# ---------------------------------------------------------------------------
def decode_block_mxfp4_to_f32(blocks_u8: np.ndarray, in_dim: int) -> np.ndarray:
    """Decode raw GGUF block_mxfp4 ``[..., (in_dim//32)*17]`` uint8 to ``[..., in_dim]`` float32.

    Exact GGUF MXFP4 half-block layout:
      byte 0      : e8m0 shared exponent -> 2^(e - 127)
      bytes 1..16 : low nibbles -> elements 0..15; high nibbles -> elements 16..31
    """
    assert in_dim % 32 == 0, f"in_dim must be multiple of 32, got {in_dim}"
    nb = in_dim // 32
    lead = blocks_u8.shape[:-1]
    assert blocks_u8.shape[-1] == nb * 17, (
        f"Expected last dim {nb * 17}, got {blocks_u8.shape[-1]}"
    )
    blk = blocks_u8.reshape(*lead, nb, 17)
    scales = _E8M0_LUT[blk[..., 0]][..., None]  # [..., nb, 1]
    codes = blk[..., 1:]  # [..., nb, 16]
    lo = _FP4_LUT[codes & 0x0F]  # [..., nb, 16]
    hi = _FP4_LUT[(codes >> 4) & 0x0F]  # [..., nb, 16]
    out = np.empty((*lead, nb, 32), dtype=np.float32)
    out[..., :16] = lo * scales
    out[..., 16:] = hi * scales
    return out.reshape(*lead, in_dim)


def pack_int4_along_n(w_int4: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 tensor ``[E, N, K]`` (int8 values in [-8, 7]) to ``[E, N//2, K]`` int8.

    Matches ModelSlim ``w4a8_pack_int4`` and Ascend ``NPUW4A8Int8MoEMethod``:
      after transposing to ``[E, K, N]``, low nibble = even N index, high nibble = odd N index.
    """
    assert w_int4.ndim == 3 and w_int4.shape[1] % 2 == 0, f"Bad shape {w_int4.shape}"
    w_i16 = w_int4.to(torch.int16)
    even = w_i16[:, 0::2, :] & 0x0F
    odd = (w_i16[:, 1::2, :] & 0x0F) * 16
    return (odd + even).to(torch.uint8).view(torch.int8).contiguous()


def decode_block_mxfp4_to_f32_torch(
    blocks_u8: torch.Tensor,
    in_dim: int,
    lut_lo: torch.Tensor,
    lut_hi: torch.Tensor,
    lut_e8: torch.Tensor,
) -> torch.Tensor:
    """Fast vectorized torch/NPU decoder for raw GGUF block_mxfp4 ``[C, N, (in_dim//32)*17]``."""
    nb = in_dim // 32
    C, N, _ = blocks_u8.shape
    blk = blocks_u8.view(C, N, nb, 17)
    sc = lut_e8[blk[..., 0].to(torch.int32)].unsqueeze(-1)
    codes = blk[..., 1:].to(torch.int32)
    lo = lut_lo[codes] * sc
    hi = lut_hi[codes] * sc
    return torch.cat([lo, hi], dim=-1).reshape(C, N, in_dim)


def quantize_mxfp4_blocks_to_w4a8_chunked(
    blocks_np: np.ndarray,
    in_dim: int,
    device: torch.device,
    group_size: int = 0,
    quant_mode: str = "mse",
    qmax: int = 7,
    chunk_size: int = 16,
) -> Dict[str, torch.Tensor]:
    """Decode MXFP4 and quantize to W4A8 directly on ``device`` in small expert chunks (<0.6 GiB peak)."""
    K, N, _ = blocks_np.shape
    lut_lo, lut_hi, lut_e8, _, _, _ = _ensure_mxfp4_consts(device)
    out: Dict[str, torch.Tensor] = {
        "weight": torch.empty((K, N // 2, in_dim), dtype=torch.int8, device=device),
        "weight_scale": torch.empty((K, N, 1), dtype=torch.float32, device=device),
        "weight_offset": torch.zeros((K, N, 1), dtype=torch.float32, device=device),
        "scale_bias": torch.empty((K, N, 1), dtype=torch.float32, device=device),
    }
    if group_size > 0:
        ng = in_dim // group_size
        out["weight_scale_second"] = torch.empty((K, N, ng), dtype=torch.float32, device=device)
        out["weight_offset_second"] = torch.zeros((K, N, ng), dtype=torch.float32, device=device)

    for e0 in range(0, K, chunk_size):
        e1 = min(K, e0 + chunk_size)
        blk_dev = torch.from_numpy(blocks_np[e0:e1]).to(device, non_blocking=False)
        w_f32 = decode_block_mxfp4_to_f32_torch(blk_dev, in_dim, lut_lo, lut_hi, lut_e8)
        del blk_dev
        qc = quantize_w4a8_int4(w_f32, group_size=group_size, quant_mode=quant_mode, qmax=qmax)
        del w_f32
        for k_name, val in qc.items():
            out[k_name][e0:e1].copy_(val)
        del qc
    return out


def unpack_int4_along_n(packed_i8: torch.Tensor) -> torch.Tensor:
    """Inverse of ``pack_int4_along_n`` for unit-test verification."""
    assert packed_i8.ndim == 3 and packed_i8.dtype == torch.int8
    E, N2, K = packed_i8.shape
    raw = packed_i8.to(torch.int16)
    lo = raw & 0x0F
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = (raw >> 4) & 0x0F
    hi = torch.where(hi >= 8, hi - 16, hi)
    out = torch.empty((E, N2 * 2, K), dtype=torch.int8, device=packed_i8.device)
    out[:, 0::2, :] = lo.to(torch.int8)
    out[:, 1::2, :] = hi.to(torch.int8)
    return out


def quantize_w4a8_int4(
    w_f32: torch.Tensor,
    group_size: int = 0,
    quant_mode: str = "mse",
    qmax: int = 7,
) -> Dict[str, torch.Tensor]:
    """Quantize FP32 expert weights ``[E, N, K]`` to Ascend W4A8_DYNAMIC tensors.

    Returns dict with:
      - ``weight``       : ``[E, N//2, K]`` int8 (packed int4 along N)
      - ``weight_scale`` : ``[E, N, 1]`` float32
      - ``weight_offset``: ``[E, N, 1]`` float32 (zeros, symmetric)
      - ``scale_bias``   : ``[E, N, 1]`` float32 = ``8.0 * sum_k(w_int4 * eff_scale)``
      - (if ``group_size > 0``) ``weight_scale_second`` & ``weight_offset_second``: ``[E, N, K//G]``
    """
    assert w_f32.ndim == 3, f"Expected 3D [E, N, K], got {w_f32.shape}"
    E, N, K = w_f32.shape
    qmin = -8 if qmax == 8 else -qmax
    eps = 1e-8

    if group_size == 0:
        amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp_min(eps)  # [E, N, 1]
        best_scale = amax / float(qmax)
        if quant_mode in ("mse", "ssz"):
            best_err = torch.full((E, N, 1), float("inf"), dtype=torch.float32, device=w_f32.device)
            ratios = (0.64, 0.68, 0.72, 0.76, 0.80, 0.84, 0.88, 0.91, 0.94, 0.97, 1.00) if quant_mode == "ssz" else (0.78, 0.84, 0.89, 0.93, 0.96, 1.00)
            for ratio in ratios:
                sc = (amax * ratio) / float(qmax)
                q = torch.clamp(torch.round(w_f32 / sc), qmin, qmax)
                err = (w_f32 - q * sc).square().mean(dim=-1, keepdim=True)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_scale = torch.where(better, sc, best_scale)
            if quant_mode == "ssz":
                # Stage 2: analytical least-squares scale refinement (ModelSlim SSZ fixed-point updates)
                for _ in range(6):
                    q = torch.clamp(torch.round(w_f32 / best_scale), qmin, qmax)
                    denom = q.square().sum(dim=-1, keepdim=True).clamp_min(1.0)
                    sc_ls = (w_f32 * q).sum(dim=-1, keepdim=True) / denom
                    sc_ls = sc_ls.clamp_min(eps)
                    q2 = torch.clamp(torch.round(w_f32 / sc_ls), qmin, qmax)
                    err2 = (w_f32 - q2 * sc_ls).square().mean(dim=-1, keepdim=True)
                    better = err2 < best_err
                    best_err = torch.where(better, err2, best_err)
                    best_scale = torch.where(better, sc_ls, best_scale)
        scale = best_scale.to(torch.float32)
        w_int4 = torch.clamp(torch.round(w_f32 / scale), qmin, qmax).to(torch.int8)
        scale_bias = (8.0 * w_int4.to(torch.float32).sum(dim=-1, keepdim=True) * scale).to(torch.float32)
        return {
            "weight": pack_int4_along_n(w_int4),
            "weight_scale": scale,
            "weight_offset": torch.zeros_like(scale),
            "scale_bias": scale_bias,
        }

    assert K % group_size == 0, f"K={K} must be divisible by group_size={group_size}"
    ng = K // group_size
    w_grp = w_f32.reshape(E, N, ng, group_size)
    g_amax = w_grp.abs().amax(dim=-1, keepdim=True).clamp_min(eps)
    g_scale = g_amax / float(qmax)
    if quant_mode in ("mse", "ssz"):
        best_err = torch.full((E, N, ng, 1), float("inf"), dtype=torch.float32, device=w_f32.device)
        best_sc = g_scale
        ratios = (0.72, 0.78, 0.84, 0.89, 0.94, 0.97, 1.00) if quant_mode == "ssz" else (0.82, 0.88, 0.94, 1.00)
        for ratio in ratios:
            sc = (g_amax * ratio) / float(qmax)
            q = torch.clamp(torch.round(w_grp / sc), qmin, qmax)
            err = (w_grp - q * sc).square().mean(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_sc = torch.where(better, sc, best_sc)
        if quant_mode == "ssz":
            for _ in range(5):
                q = torch.clamp(torch.round(w_grp / best_sc), qmin, qmax)
                denom = q.square().sum(dim=-1, keepdim=True).clamp_min(1.0)
                sc_ls = ((w_grp * q).sum(dim=-1, keepdim=True) / denom).clamp_min(eps)
                q2 = torch.clamp(torch.round(w_grp / sc_ls), qmin, qmax)
                err2 = (w_grp - q2 * sc_ls).square().mean(dim=-1, keepdim=True)
                better = err2 < best_err
                best_err = torch.where(better, err2, best_err)
                best_sc = torch.where(better, sc_ls, best_sc)
        g_scale = best_sc
    ch_scale = g_scale.amax(dim=2, keepdim=True).clamp_min(eps)
    scale_second = (g_scale / ch_scale).squeeze(-1).to(torch.float32)
    scale = ch_scale.squeeze(-1).to(torch.float32)
    eff_scale = scale.unsqueeze(-1) * scale_second.unsqueeze(-1)
    w_int4_grp = torch.clamp(torch.round(w_grp / eff_scale), qmin, qmax).to(torch.int8)
    w_int4 = w_int4_grp.reshape(E, N, K)
    scale_bias = (
        8.0 * (w_int4_grp.to(torch.float32).sum(dim=-1) * eff_scale.squeeze(-1)).sum(dim=-1, keepdim=True)
    ).to(torch.float32)
    return {
        "weight": pack_int4_along_n(w_int4),
        "weight_scale": scale,
        "weight_offset": torch.zeros_like(scale),
        "weight_scale_second": scale_second,
        "weight_offset_second": torch.zeros_like(scale_second),
        "scale_bias": scale_bias,
    }


def _open_gguf_layer_blocks(weight_path_tmpl: str, layer_idx: int):
    """Return memmap views (gate, up, down) [E_all, OUT, nb*17] for ``layer_idx``."""
    try:
        from sglang.srt.layers.moe import kt_stream_prefill as stream

        if stream._GGUF_TMPL:
            return stream._gguf_layer_blocks(layer_idx)
    except Exception:
        pass
    from gguf import GGUFReader

    path = weight_path_tmpl.format(layer_idx=layer_idx)
    reader = GGUFReader(path)
    byname = {t.name: t for t in reader.tensors}
    return tuple(
        byname[f"blk.{layer_idx}.{n}.weight"].data
        for n in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
    )


def load_resident_mxfp4_blocks_tp(
    weight_path_tmpl: str,
    layer_idx: int,
    resident_ids: List[int],
    H: int,
    I_local: int,
    tp_rank: int,
    tp_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice raw GGUF block_mxfp4 for ``resident_ids`` and TP rank.

    Returns contiguous uint8 arrays:
      - ``w13_blk``: ``[K, 2 * I_local, (H // 32) * 17]``
      - ``w2_blk`` : ``[K, H, (I_local // 32) * 17]``
    """
    gate, up, down = _open_gguf_layer_blocks(weight_path_tmpl, layer_idx)
    K = len(resident_ids)
    row_h_bytes = (H // 32) * 17
    row_i_local_bytes = (I_local // 32) * 17
    i0 = tp_rank * I_local
    i1 = i0 + I_local
    d0 = tp_rank * row_i_local_bytes
    d1 = d0 + row_i_local_bytes

    w13 = np.empty((K, 2 * I_local, row_h_bytes), dtype=np.uint8)
    w2 = np.empty((K, H, row_i_local_bytes), dtype=np.uint8)
    for slot, eid in enumerate(resident_ids):
        w13[slot, :I_local, :] = gate[eid, i0:i1, :]
        w13[slot, I_local:, :] = up[eid, i0:i1, :]
        w2[slot, :, :] = down[eid, :, d0:d1]
    return w13, w2


# ---------------------------------------------------------------------------
# Integration hooks called by KTEPWrapperMethod
# ---------------------------------------------------------------------------
def create_weights_4bit(
    wrapper,
    layer: torch.nn.Module,
    num_gpu_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    extra_weight_attrs: Dict[str, Any],
) -> None:
    """Create 4-bit-sized resident parameters on NPU without allocating 8-bit buffers."""
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported
    from sglang.srt.utils import set_weight_attrs

    mode = get_resident_4bit_mode()
    layer._kt_4bit_mode = mode
    layer._kt_4bit_meta = {
        "K": num_gpu_experts,
        "H": hidden_size,
        "I_local": intermediate_size_per_partition,
    }
    attrs = dict(extra_weight_attrs)
    attrs["quant_method"] = FusedMoeWeightScaleSupported.CHANNEL.value

    if mode == "mxfp4":
        row_h_bytes = (hidden_size // 32) * 17
        row_i_bytes = (intermediate_size_per_partition // 32) * 17
        w13_mxfp4 = torch.nn.Parameter(
            torch.empty((num_gpu_experts, 2 * intermediate_size_per_partition, row_h_bytes), dtype=torch.uint8),
            requires_grad=False,
        )
        w2_mxfp4 = torch.nn.Parameter(
            torch.empty((num_gpu_experts, hidden_size, row_i_bytes), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.register_parameter("w13_mxfp4", w13_mxfp4)
        layer.register_parameter("w2_mxfp4", w2_mxfp4)

        for pname, dt in (
            ("w13_weight", torch.int8),
            ("w2_weight", torch.int8),
            ("w13_weight_scale", torch.float32),
            ("w2_weight_scale", torch.float32),
        ):
            p = torch.nn.Parameter(torch.empty((1,), dtype=dt), requires_grad=False)
            layer.register_parameter(pname, p)
            set_weight_attrs(p, attrs)
        layer.w13_input_scale = None
        layer.w2_input_scale = None
        layer.w13_weight_offset = None
        layer.w2_weight_offset = None
        return

    # mode == "w4a8"
    G13, G2 = get_w4a8_group_sizes()
    w13_weight = torch.nn.Parameter(
        torch.empty((num_gpu_experts, intermediate_size_per_partition, hidden_size), dtype=torch.int8),
        requires_grad=False,
    )
    w2_weight = torch.nn.Parameter(
        torch.empty((num_gpu_experts, hidden_size // 2, intermediate_size_per_partition), dtype=torch.int8),
        requires_grad=False,
    )
    w13_scale = torch.nn.Parameter(
        torch.ones((num_gpu_experts, 2 * intermediate_size_per_partition, 1), dtype=torch.float32),
        requires_grad=False,
    )
    w2_scale = torch.nn.Parameter(
        torch.ones((num_gpu_experts, hidden_size, 1), dtype=torch.float32),
        requires_grad=False,
    )
    w13_offset = torch.nn.Parameter(
        torch.zeros((num_gpu_experts, 2 * intermediate_size_per_partition, 1), dtype=torch.float32),
        requires_grad=False,
    )
    w2_offset = torch.nn.Parameter(
        torch.zeros((num_gpu_experts, hidden_size, 1), dtype=torch.float32),
        requires_grad=False,
    )
    w13_scale_bias = torch.nn.Parameter(
        torch.zeros((num_gpu_experts, 2 * intermediate_size_per_partition, 1), dtype=torch.float32),
        requires_grad=False,
    )
    w2_scale_bias = torch.nn.Parameter(
        torch.zeros((num_gpu_experts, hidden_size, 1), dtype=torch.float32),
        requires_grad=False,
    )
    for pname, param in (
        ("w13_weight", w13_weight),
        ("w2_weight", w2_weight),
        ("w13_weight_scale", w13_scale),
        ("w2_weight_scale", w2_scale),
        ("w13_weight_offset", w13_offset),
        ("w2_weight_offset", w2_offset),
        ("w13_scale_bias", w13_scale_bias),
        ("w2_scale_bias", w2_scale_bias),
    ):
        layer.register_parameter(pname, param)
        set_weight_attrs(param, attrs)

    if G13 > 0:
        for pname in ("w13_weight_scale_second", "w13_weight_offset_second"):
            p = torch.nn.Parameter(
                torch.zeros((num_gpu_experts, 2 * intermediate_size_per_partition, hidden_size // G13), dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter(pname, p)
            set_weight_attrs(p, attrs)
    if G2 > 0:
        for pname in ("w2_weight_scale_second", "w2_weight_offset_second"):
            p = torch.nn.Parameter(
                torch.zeros((num_gpu_experts, hidden_size, intermediate_size_per_partition // G2), dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter(pname, p)
            set_weight_attrs(p, attrs)

    layer.w13_input_scale = None
    layer.w2_input_scale = None


def prepare_moe_runner_4bit(wrapper, layer: torch.nn.Module) -> None:
    """Swap scheme kernels to NPUW4A8Int8MoEMethod when KT_RESIDENT_4BIT_MODE=w4a8."""
    if get_resident_4bit_mode() != "w4a8":
        return
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import NPUW4A8Int8MoEMethod

    G13, G2 = get_w4a8_group_sizes()
    scheme = getattr(layer, "scheme", None)
    if scheme is None:
        raise RuntimeError("KT_RESIDENT_4BIT_MODE=w4a8 requires layer.scheme (compressed-tensors)")
    scheme.w13_kernel = NPUW4A8Int8MoEMethod(is_per_channel_weight=(G13 == 0), activation_use_clip=False)
    scheme.w2_kernel = NPUW4A8Int8MoEMethod(is_per_channel_weight=(G2 == 0), activation_use_clip=False)


def _w4a8_cache_file(
    layer_idx: int, K: int, tp_rank: int, tp_size: int, G: int, qmode: str, qmax: int, mask_hash: str
) -> Optional[Path]:
    cdir = os.environ.get("KT_W4A8_CACHE_DIR", "").strip()
    if not cdir:
        return None
    p = Path(cdir)
    p.mkdir(parents=True, exist_ok=True)
    return p / f"layer_{layer_idx:02d}_tp{tp_rank}of{tp_size}_k{K}_g{G}_{qmode}_q{qmax}_{mask_hash}.pt"


def process_weights_after_loading_4bit(wrapper, layer: torch.nn.Module) -> None:
    """Populate 4-bit resident tensors from native MXFP4 GGUF and finalize NPU layouts."""
    mode = get_resident_4bit_mode()
    meta = layer._kt_4bit_meta
    K, H, I_local = meta["K"], meta["H"], meta["I_local"]
    layer_idx = int(wrapper.kt_config.layer_idx)
    tp_rank = int(wrapper.tp_rank)
    tp_size = int(getattr(wrapper, "tp_size", 1))
    device = layer.w13_weight.device

    mask_cpu = wrapper.gpu_experts_mask.detach().to("cpu")
    resident_ids = torch.nonzero(mask_cpu, as_tuple=False).view(-1).tolist()
    assert len(resident_ids) == K, f"Expected {K} resident experts, got {len(resident_ids)}"

    t0 = time.perf_counter()
    if mode == "mxfp4":
        w13_np, w2_np = load_resident_mxfp4_blocks_tp(
            wrapper.kt_config.weight_path, layer_idx, resident_ids, H, I_local, tp_rank, tp_size
        )
        layer.w13_mxfp4.data.copy_(torch.from_numpy(w13_np), non_blocking=False)
        layer.w2_mxfp4.data.copy_(torch.from_numpy(w2_np), non_blocking=False)
        _ensure_mxfp4_consts(device)
        _ensure_mxfp4_scratch(device, K, H, I_local)
        layer.scheme.w13_kernel._set_dispatcher_output_dtype(layer, "int8")
        dt = time.perf_counter() - t0
        if layer_idx in (0, 20, 42):
            logger.warning(
                "[KT_RESIDENT_4BIT:mxfp4] layer=%d rank=%d/%d K=%d loaded HBM w13=%s w2=%s in %.2fs",
                layer_idx, tp_rank, tp_size, K, tuple(layer.w13_mxfp4.shape), tuple(layer.w2_mxfp4.shape), dt,
            )
        return

    # mode == "w4a8"
    G13, G2 = get_w4a8_group_sizes()
    qmode = get_w4a8_quant_mode()
    qmax = get_w4a8_qmax()
    mhash = hashlib.sha1(",".join(map(str, resident_ids)).encode()).hexdigest()[:10]
    g_tag = f"{G13}" if G13 == G2 else f"{G13}_{G2}"
    cache_path = _w4a8_cache_file(layer_idx, K, tp_rank, tp_size, g_tag, qmode, qmax, mhash)

    if cache_path is not None and cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        q13, q2 = payload["q13"], payload["q2"]
        src_tag = "cache"
        for prefix, qd, g_sz in (("w13", q13, G13), ("w2", q2, G2)):
            getattr(layer, f"{prefix}_weight").data.copy_(qd["weight"].to(device))
            getattr(layer, f"{prefix}_weight_scale").data.copy_(qd["weight_scale"].to(device))
            getattr(layer, f"{prefix}_weight_offset").data.copy_(qd["weight_offset"].to(device))
            getattr(layer, f"{prefix}_scale_bias").data.copy_(qd["scale_bias"].to(device))
            if g_sz > 0:
                getattr(layer, f"{prefix}_weight_scale_second").data.copy_(qd["weight_scale_second"].to(device))
                getattr(layer, f"{prefix}_weight_offset_second").data.copy_(qd["weight_offset_second"].to(device))
    else:
        w13_np, w2_np = load_resident_mxfp4_blocks_tp(
            wrapper.kt_config.weight_path, layer_idx, resident_ids, H, I_local, tp_rank, tp_size
        )
        chunk_sz = int(os.environ.get("KT_W4A8_QUANT_CHUNK", "32") or "32")
        q13 = quantize_mxfp4_blocks_to_w4a8_chunked(
            w13_np, H, device=device, group_size=G13, quant_mode=qmode, qmax=qmax, chunk_size=chunk_sz
        )
        del w13_np
        q2 = quantize_mxfp4_blocks_to_w4a8_chunked(
            w2_np, I_local, device=device, group_size=G2, quant_mode=qmode, qmax=qmax, chunk_size=chunk_sz
        )
        del w2_np
        src_tag = "npu_quantized"
        for prefix, qd, g_sz in (("w13", q13, G13), ("w2", q2, G2)):
            getattr(layer, f"{prefix}_weight").data.copy_(qd["weight"])
            getattr(layer, f"{prefix}_weight_scale").data.copy_(qd["weight_scale"])
            getattr(layer, f"{prefix}_weight_offset").data.copy_(qd["weight_offset"])
            getattr(layer, f"{prefix}_scale_bias").data.copy_(qd["scale_bias"])
            if g_sz > 0:
                getattr(layer, f"{prefix}_weight_scale_second").data.copy_(qd["weight_scale_second"])
                getattr(layer, f"{prefix}_weight_offset_second").data.copy_(qd["weight_offset_second"])
        if cache_path is not None and os.environ.get("KT_W4A8_SAVE_CACHE", "0") == "1":
            tmp = cache_path.with_suffix(".pt.tmp")
            torch.save(
                {"q13": {k: v.cpu() for k, v in q13.items()}, "q2": {k: v.cpu() for k, v in q2.items()}},
                tmp,
            )
            tmp.replace(cache_path)
        del q13, q2

    layer.scheme.w13_kernel.process_weights_after_loading(layer, "w13")
    layer.scheme.w2_kernel.process_weights_after_loading(layer, "w2")
    dt = time.perf_counter() - t0
    if layer_idx in (0, 20, 42):
        logger.warning(
            "[KT_RESIDENT_4BIT:w4a8] layer=%d rank=%d/%d K=%d G=%s mode=%s src=%s "
            "w13=%s(%s) w2=%s(%s) in %.2fs",
            layer_idx, tp_rank, tp_size, K, g_tag, qmode, src_tag,
            tuple(layer.w13_weight.shape), layer.w13_weight.dtype,
            tuple(layer.w2_weight.shape), layer.w2_weight.dtype,
            dt,
        )


def apply_mxfp4_resident(wrapper, layer: torch.nn.Module, dispatch_output):
    """Scheme 2 forward: active-only AscendC MXFP4->NZ into shared scratch + native AscendMoeRunner."""
    from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo

    meta = layer._kt_4bit_meta
    K, H, I_local = meta["K"], meta["H"], meta["I_local"]
    device = layer.w13_mxfp4.device
    scratch = _ensure_mxfp4_scratch(device, K, H, I_local)
    lutLo, lutHi, lutE8, scOff, codeOff, scaleOff = _ensure_mxfp4_consts(device)
    lib = get_active_mxfp4_lib()

    stream = ctypes.c_void_p(int(torch.npu.current_stream(device).npu_stream))
    blkdim = _active_blockdim()
    P = ctypes.c_void_p
    p_tok = P(int(dispatch_output.expert_tokens.data_ptr()))
    glt = int(dispatch_output.group_list_type)
    p_lutLo, p_lutHi, p_lutE8 = P(int(lutLo.data_ptr())), P(int(lutHi.data_ptr())), P(int(lutE8.data_ptr()))
    p_scOff, p_codeOff, p_scaleOff = P(int(scOff.data_ptr())), P(int(codeOff.data_ptr())), P(int(scaleOff.data_ptr()))

    use_bf16 = _use_bf16_scale()
    if use_bf16:
        lib.launch_mxfp4_active_blk_nz_bf16(
            stream, blkdim,
            P(int(layer.w13_mxfp4.data_ptr())),
            P(int(scratch["w13_nz"].data_ptr())),
            P(int(scratch["s13_bf16"].data_ptr())),
            p_tok, p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff,
            K, 2 * I_local, H, glt,
        )
        lib.launch_mxfp4_active_blk_nz_bf16(
            stream, blkdim,
            P(int(layer.w2_mxfp4.data_ptr())),
            P(int(scratch["w2_nz"].data_ptr())),
            P(int(scratch["s2_bf16"].data_ptr())),
            p_tok, p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff,
            K, H, I_local, glt,
        )
    else:
        lib.launch_mxfp4_active_blk_nz(
            stream, blkdim,
            P(int(layer.w13_mxfp4.data_ptr())),
            P(int(scratch["w13_nz"].data_ptr())),
            P(int(scratch["s13_f32"].data_ptr())),
            p_tok, p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff,
            K, 2 * I_local, H, glt,
        )
        lib.launch_mxfp4_active_blk_nz(
            stream, blkdim,
            P(int(layer.w2_mxfp4.data_ptr())),
            P(int(scratch["w2_nz"].data_ptr())),
            P(int(scratch["s2_f32"].data_ptr())),
            p_tok, p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff,
            K, H, I_local, glt,
        )
        scratch["s13_bf16"].copy_(scratch["s13_f32"])
        scratch["s2_bf16"].copy_(scratch["s2_f32"])

    akey = (int(wrapper.kt_config.layer_idx), int(dispatch_output.hidden_states.shape[0]))
    if akey not in _AUDIT_LOGGED and wrapper.kt_config.layer_idx == 0:
        _AUDIT_LOGGED.add(akey)
        logger.info(
            "[KT_RESIDENT_4BIT:mxfp4 AUDIT] layer=0 K=%d bf16_scale=%s tokens_expanded=%d",
            K, use_bf16, int(dispatch_output.hidden_states.shape[0]),
        )

    quant_info = AscendQuantInfo(
        w13_weight=scratch["w13_nz"],
        w2_weight=scratch["w2_nz"],
        w13_weight_scale=scratch["s13_bf16"],
        w2_weight_scale=scratch["s2_bf16"],
        w13_weight_offset=None,
        w2_weight_offset=None,
        w13_weight_bias=None,
        w2_weight_bias=None,
        w13_scale_bias=None,
        w2_scale_bias=None,
    )
    return layer.scheme.runner.run(dispatch_output, quant_info)



# ---------------------------------------------------------------------------
# Lightweight Routing Frequency Collector & Hit-Rate Telemetry (tp_rank == 0)
# ---------------------------------------------------------------------------
import atexit

_FREQ_OUT_PATH = os.environ.get("KT_COLLECT_FREQ_OUT", "").strip()
_FREQ_NPU: Optional[torch.Tensor] = None
_FREQ_ONES_CACHE: Dict[Tuple[str, int], torch.Tensor] = {}
_FREQ_FLUSH_COUNT = 0
_FREQ_ATEXIT_REGISTERED = False


def _flush_freq_table() -> None:
    if not _FREQ_OUT_PATH or _FREQ_NPU is None:
        return
    try:
        arr = _FREQ_NPU.detach().to("cpu", dtype=torch.float32)
        out_p = Path(_FREQ_OUT_PATH)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(".pt.tmp")
        torch.save(arr, tmp)
        tmp.replace(out_p)
    except Exception as exc:
        logger.warning("[KT_FREQ_COLLECT] flush failed: %s", exc)


def record_routing_freq(layer_idx: int, topk_ids: torch.Tensor, num_layers: int = 43, num_experts: int = 256) -> None:
    """Accumulate global logical expert routing counts on device (ACLGraph-safe!)."""
    global _FREQ_NPU, _FREQ_FLUSH_COUNT, _FREQ_ATEXIT_REGISTERED
    if not _FREQ_OUT_PATH:
        return
    if _FREQ_NPU is None:
        _FREQ_NPU = torch.zeros((num_layers, num_experts), dtype=torch.float32, device=topk_ids.device)
        if not _FREQ_ATEXIT_REGISTERED:
            atexit.register(_flush_freq_table)
            _FREQ_ATEXIT_REGISTERED = True
    flat = topk_ids.reshape(-1).to(torch.int64)
    key = (str(topk_ids.device), int(flat.numel()))
    ones = _FREQ_ONES_CACHE.get(key)
    if ones is None:
        ones = torch.ones((flat.numel(),), dtype=torch.float32, device=topk_ids.device)
        _FREQ_ONES_CACHE[key] = ones
    _FREQ_NPU[layer_idx].scatter_add_(0, flat, ones)
    # Periodic flush outside graph capture (prefill / eager) on last layer
    if layer_idx == num_layers - 1:
        try:
            capturing = torch.npu.is_current_stream_capturing()
        except Exception:
            capturing = False
        if not capturing:
            _FREQ_FLUSH_COUNT += 1
            if _FREQ_FLUSH_COUNT % 5 == 0:
                _flush_freq_table()

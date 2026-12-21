#!/usr/bin/env python3
"""CPU-only unit tests for Scheme 1 (W4A8) & Scheme 2 (MXFP4) resident 4-bit code & real Layer 0 GGUF.

Designed to run in a strict ZERO-NPU container (no /dev/davinci* mounted) without triggering
sglang's top-level ``is_npu()`` device probe.
"""

import ast
import ctypes
import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _load_kt4_standalone():
    path = Path("/experiment/sglang/python/sglang/srt/layers/moe/kt_resident_4bit.py")
    spec = importlib.util.spec_from_file_location("kt_resident_4bit", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


kt4 = _load_kt4_standalone()


def test_int4_pack_unpack_roundtrip():
    torch.manual_seed(42)
    w = torch.randint(-8, 8, (4, 16, 32), dtype=torch.int8)
    packed = kt4.pack_int4_along_n(w)
    assert packed.shape == (4, 8, 32) and packed.dtype == torch.int8
    unpacked = kt4.unpack_int4_along_n(packed)
    assert torch.equal(w, unpacked), "INT4 pack/unpack mismatch!"
    w0 = torch.tensor([[[3, -5], [-2, 7]]], dtype=torch.int8)
    p0 = kt4.pack_int4_along_n(w0)
    assert int(p0[0, 0, 0].item()) & 0x0F == 3
    assert ((int(p0[0, 0, 0].item()) >> 4) & 0x0F) == ((-2) & 0x0F)
    print("[PASS] test_int4_pack_unpack_roundtrip")


def test_mxfp4_decode_synthetic():
    blk = np.zeros((1, 1, 17), dtype=np.uint8)
    blk[0, 0, 0] = 127  # 2^0 = 1.0
    for i in range(16):
        lo_code = i
        hi_code = 15 - i
        blk[0, 0, 1 + i] = (hi_code << 4) | lo_code
    dec = kt4.decode_block_mxfp4_to_f32(blk, 32)
    assert dec.shape == (1, 1, 32)
    np.testing.assert_allclose(dec[0, 0, :16], kt4._FP4_LUT[:16], atol=0.0)
    np.testing.assert_allclose(dec[0, 0, 16:], kt4._FP4_LUT[::-1], atol=0.0)
    print("[PASS] test_mxfp4_decode_synthetic")


def test_w4a8_quant_and_scale_bias_real_layer0():
    gguf_tmpl = "/models/DeepSeek-V4-Flash-0731-CPU-GGUF/dsv4_layer{layer_idx}_mxfp4.gguf"
    if not Path(gguf_tmpl.format(layer_idx=0)).is_file():
        gguf_tmpl = "/workspace/gguf/dsv4_layer{layer_idx}_mxfp4.gguf"
    assert Path(gguf_tmpl.format(layer_idx=0)).is_file(), f"Missing GGUF at {gguf_tmpl}"

    w13_blk, w2_blk = kt4.load_resident_mxfp4_blocks_tp(
        gguf_tmpl, 0, [0, 1, 2, 3], 4096, 1024, tp_rank=0, tp_size=2
    )
    assert w13_blk.shape == (4, 2048, 2176) and w13_blk.dtype == np.uint8
    assert w2_blk.shape == (4, 4096, 544) and w2_blk.dtype == np.uint8

    w13_f32 = torch.from_numpy(kt4.decode_block_mxfp4_to_f32(w13_blk, 4096))
    w2_f32 = torch.from_numpy(kt4.decode_block_mxfp4_to_f32(w2_blk, 1024))
    assert torch.isfinite(w13_f32).all() and torch.isfinite(w2_f32).all()

    torch.manual_seed(7)
    x = torch.randn((4, 4096), dtype=torch.float32) * 0.5
    y13_ref = torch.stack([x[i] @ w13_f32[i].T for i in range(4)])

    # Also measure W8A8 per-channel reference cosine on the exact same real DSV4 Layer 0 weights
    amax8 = w13_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    s8 = amax8 / 127.0
    w8_deq = torch.clamp(torch.round(w13_f32 / s8), -127, 127) * s8
    y13_w8 = torch.stack([x[i] @ w8_deq[i].T for i in range(4)])
    cos_w8 = F.cosine_similarity(y13_ref.reshape(1, -1), y13_w8.reshape(1, -1)).item()
    print(f"  [REAL DSV4 L0 w13 w8a8_ref  ] weight_mse={(w13_f32 - w8_deq).square().mean().item():.6e} matmul_cos={cos_w8:.6f}")

    mse_scores = {}
    for label, G, qmode in (
        ("pc_minmax", 0, "minmax"),
        ("pc_mse", 0, "mse"),
        ("pg128_mse", 128, "mse"),
        ("pg256_mse", 256, "mse"),
    ):
        q = kt4.quantize_w4a8_int4(w13_f32, group_size=G, quant_mode=qmode, qmax=7)
        w_unp = kt4.unpack_int4_along_n(q["weight"]).float()
        if G == 0:
            deq = w_unp * q["weight_scale"]
            expected_sb = 8.0 * w_unp.sum(dim=-1, keepdim=True) * q["weight_scale"]
        else:
            E, N, K = w_unp.shape
            eff = q["weight_scale"].unsqueeze(-1) * q["weight_scale_second"].unsqueeze(-1)
            deq = (w_unp.reshape(E, N, K // G, G) * eff).reshape(E, N, K)
            expected_sb = 8.0 * deq.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(q["scale_bias"], expected_sb, rtol=1e-5, atol=1e-5)
        y_q = torch.stack([x[i] @ deq[i].T for i in range(4)])
        cos = F.cosine_similarity(y13_ref.reshape(1, -1), y_q.reshape(1, -1)).item()
        wmse = (w13_f32 - deq).square().mean().item()
        mse_scores[label] = (wmse, cos)
        print(f"  [REAL DSV4 L0 w13 {label:10s}] weight_mse={wmse:.6e} matmul_cos={cos:.6f}")

    assert mse_scores["pc_mse"][0] <= mse_scores["pc_minmax"][0] + 1e-12
    assert mse_scores["pg128_mse"][0] < mse_scores["pc_mse"][0]
    assert mse_scores["pc_mse"][1] > 0.96, f"Unexpectedly low W4A8 pc_mse cos: {mse_scores['pc_mse'][1]}"
    print("[PASS] test_w4a8_quant_and_scale_bias_real_layer0")


def test_create_weights_4bit_shapes_and_no_8bit_oom():
    # Provide minimal stubs for sglang submodules so no NPU device probe runs.
    class _FakeScaleEnum:
        class CHANNEL:
            value = "channel"

    def _fake_set_weight_attrs(param, attrs):
        for k, v in attrs.items():
            setattr(param, k, v)

    mod_triton = types.ModuleType("sglang.srt.layers.moe.fused_moe_triton")
    mod_triton.FusedMoeWeightScaleSupported = _FakeScaleEnum
    mod_utils = types.ModuleType("sglang.srt.utils")
    mod_utils.set_weight_attrs = _fake_set_weight_attrs
    saved = {}
    for name, mod in (
        ("sglang", types.ModuleType("sglang")),
        ("sglang.srt", types.ModuleType("sglang.srt")),
        ("sglang.srt.layers", types.ModuleType("sglang.srt.layers")),
        ("sglang.srt.layers.moe", types.ModuleType("sglang.srt.layers.moe")),
        ("sglang.srt.layers.moe.fused_moe_triton", mod_triton),
        ("sglang.srt.utils", mod_utils),
    ):
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    try:
        for mode, K in (("mxfp4", 128), ("mxfp4", 160), ("w4a8", 128), ("w4a8", 160)):
            os.environ["KT_RESIDENT_4BIT_MODE"] = mode
            os.environ["KT_W4A8_GROUP_SIZE"] = "0"
            layer = torch.nn.Module()
            kt4.create_weights_4bit(
                wrapper=None,
                layer=layer,
                num_gpu_experts=K,
                hidden_size=4096,
                intermediate_size_per_partition=1024,
                extra_weight_attrs={"weight_loader": lambda *a, **k: None},
            )
            total_bytes = sum(p.numel() * p.element_size() for p in layer.parameters())
            # Must stay strictly under 4-bit footprint (vs 8-bit ~0.504 GiB/expert/43L)
            assert total_bytes * 43 < (K * 0.28) * (1024**3), f"{mode} K={K} allocated too much: {total_bytes}"
            print(
                f"  [create_weights_4bit mode={mode:5s} K={K:3d}] "
                f"1L={total_bytes/1024**3:.3f} GiB -> 43L={total_bytes*43/1024**3:.2f} GiB/card"
            )
    finally:
        os.environ["KT_RESIDENT_4BIT_MODE"] = "off"
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    print("[PASS] test_create_weights_4bit_shapes_and_no_8bit_oom")


def test_compiled_so_symbols():
    so_path = Path("/experiment/mxfp4-kernel/libmxfp4active.so")
    assert so_path.is_file(), f"Missing {so_path}"
    lib = ctypes.CDLL(str(so_path))
    for sym in ("launch_mxfp4_active_blk_nz", "launch_mxfp4_active_blk_nz_bf16", "launch_mxfp4_fused_blk_nz"):
        assert hasattr(lib, sym), f"Missing symbol {sym}"
    print("[PASS] test_compiled_so_symbols")


def test_kt_ep_wrapper_patch_ast_and_anchors():
    p = Path("/experiment/sglang/python/sglang/srt/layers/moe/kt_ep_wrapper.py")
    src = p.read_text()
    ast.parse(src)
    for token in (
        "import kt_resident_4bit as _kt4",
        "_kt4.create_weights_4bit",
        "_kt4.process_weights_after_loading_4bit",
        "_kt4.prepare_moe_runner_4bit",
        "_kt4.apply_mxfp4_resident",
        "if _kt4.is_resident_4bit_enabled():\n            return -1",
    ):
        assert token in src, f"Missing expected patch hook: {token}"
    print("[PASS] test_kt_ep_wrapper_patch_ast_and_anchors")


if __name__ == "__main__":
    test_int4_pack_unpack_roundtrip()
    test_mxfp4_decode_synthetic()
    test_w4a8_quant_and_scale_bias_real_layer0()
    test_create_weights_4bit_shapes_and_no_8bit_oom()
    test_compiled_so_symbols()
    test_kt_ep_wrapper_patch_ast_and_anchors()
    print("\nALL 6 CPU TESTS PASSED!")


import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_npu

torch.npu.config.allow_internal_format = True


def encode_pc_scale_int64(E: int, N: int, device):
    s = np.full((E, 1, N), 0.01, dtype=np.float32)
    s.dtype = np.uint32
    return torch.from_numpy(s.astype(np.int64)).to(device)


def make_w8a8_layer(E: int, H: int, I: int, device):
    w13 = torch.randint(-127, 128, (E, H, 2 * I), dtype=torch.int8, device=device)
    w13 = torch_npu.npu_format_cast(w13, 29)
    s13 = torch.ones((E, 2 * I), dtype=torch.bfloat16, device=device) * 0.01
    w2 = torch.randint(-127, 128, (E, I, H), dtype=torch.int8, device=device)
    w2 = torch_npu.npu_format_cast(w2, 29)
    s2 = torch.ones((E, H), dtype=torch.bfloat16, device=device) * 0.01
    return w13, s13, w2, s2


def make_w4a8_layer(E: int, H: int, I: int, device):
    # Ascend W4A8 INT4 packed NZ contract: [E, K, N//2] int8 -> NZ(29) -> view(int32)
    w13_i8 = torch.randint(-128, 127, (E, H, I), dtype=torch.int8, device=device)
    w13 = torch_npu.npu_format_cast(w13_i8, 29).view(torch.int32).contiguous()
    s13 = encode_pc_scale_int64(E, 2 * I, device)
    b13 = torch.zeros((E, 2 * I), dtype=torch.float32, device=device)

    w2_i8 = torch.randint(-128, 127, (E, I, H // 2), dtype=torch.int8, device=device)
    w2 = torch_npu.npu_format_cast(w2_i8, 29).view(torch.int32).contiguous()
    s2 = encode_pc_scale_int64(E, H, device)
    b2 = torch.zeros((E, H), dtype=torch.float32, device=device)
    return w13, s13, b13, w2, s2, b2


def run_w8a8(x_bf16, w13, s13, w2, s2, group_list):
    xq, x_scale = torch_npu.npu_dynamic_quant(x_bf16)
    out1 = torch.ops.npu.npu_grouped_matmul(
        x=[xq], weight=[w13],
        scale=[s13],
        per_token_scale=[x_scale],
        split_item=2,
        group_list_type=1,
        group_type=0,
        group_list=group_list,
        output_dtype=torch.bfloat16,
    )[0]
    act = torch_npu.npu_swiglu(out1)
    aq, a_scale = torch_npu.npu_dynamic_quant(act)
    out2 = torch.ops.npu.npu_grouped_matmul(
        x=[aq], weight=[w2],
        scale=[s2],
        per_token_scale=[a_scale],
        split_item=2,
        group_list_type=1,
        group_type=0,
        group_list=group_list,
        output_dtype=torch.bfloat16,
    )[0]
    return out2


def run_w4a8(x_bf16, w13, s13, b13, w2, s2, b2, group_list):
    xq, x_scale = torch_npu.npu_dynamic_quant(x_bf16)
    out1 = torch.ops.npu.npu_grouped_matmul(
        x=[xq], weight=[w13],
        bias=[b13],
        scale=[s13],
        per_token_scale=[x_scale],
        split_item=2,
        group_list_type=1,
        group_type=0,
        group_list=group_list,
        output_dtype=torch.bfloat16,
    )[0]
    act = torch_npu.npu_swiglu(out1)
    aq, a_scale = torch_npu.npu_dynamic_quant(act)
    out2 = torch.ops.npu.npu_grouped_matmul(
        x=[aq], weight=[w2],
        bias=[b2],
        scale=[s2],
        per_token_scale=[a_scale],
        split_item=2,
        group_list_type=1,
        group_type=0,
        group_list=group_list,
        output_dtype=torch.bfloat16,
    )[0]
    return out2


def bench_graph_fn(fn, n_warmup=15, n_iters=60):
    fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        _ = fn()
    torch.npu.synchronize()
    for _ in range(n_warmup):
        g.replay()
    torch.npu.synchronize()
    e0 = torch.npu.Event(enable_timing=True)
    e1 = torch.npu.Event(enable_timing=True)
    e0.record()
    for _ in range(n_iters):
        g.replay()
    e1.record()
    torch.npu.synchronize()
    return float(e0.elapsed_time(e1)) / n_iters  # ms per replay



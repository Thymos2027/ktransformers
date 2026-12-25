#!/usr/bin/env python3
"""Stage 0 Isolated Micro-Gate on NPU 2:
Quantify (1) empty-group overhead delta(E -> 256) in npu_grouped_matmul for E in {32, 64, 72, 160, 256}
at m_active=6 distinct experts, (2) L2-Cold multi-slot vs L2-Hot single-slot latency, and
(3) TP1 (I=2048) vs TP2 (I=1024), W8A8 vs W4A8 (per-channel), m_act=3 vs m_act=6.

Runs purely inside NPUGraph with torch.npu.Event timing.
"""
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


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/experiment/logs/gate_gmm_e_sweep.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    H = 4096

    results = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": "Ascend 910B4-1 (NPU 2)",
        "e_sweep": {},
        "l2_cold_vs_hot": {},
    }

    # Part 1: E sweep (32, 64, 72, 160, 256) at m_act=6 distinct experts (and m_act=3 reference)
    for cfg_name, I, prec in [
        ("tp1_w8a8", 2048, "w8a8"),
        ("tp1_w4a8", 2048, "w4a8"),
        ("tp2_w8a8", 1024, "w8a8"),
        ("tp2_w4a8", 1024, "w4a8"),
    ]:
        results["e_sweep"][cfg_name] = {}
        for E in (32, 64, 72, 160, 256):
            torch.npu.empty_cache()
            if prec == "w8a8":
                weights = make_w8a8_layer(E, H, I, device)
            else:
                weights = make_w4a8_layer(E, H, I, device)

            entry = {}
            for m_act in (3, 6):
                x = torch.randn((m_act, H), dtype=torch.bfloat16, device=device)
                gl = torch.zeros((E,), dtype=torch.int64, device=device)
                # Spread m_act distinct experts evenly across [0, E-1]
                stride = max(1, E // m_act)
                for idx in range(m_act):
                    gl[(idx * stride) % E] = 1

                if prec == "w8a8":
                    fn = lambda: run_w8a8(x, *weights, gl)
                else:
                    fn = lambda: run_w4a8(x, *weights, gl)

                ms_1L = bench_graph_fn(fn, n_warmup=15, n_iters=80)
                entry[f"m{m_act}_us_1L"] = round(ms_1L * 1000.0, 2)
                entry[f"m{m_act}_ms_43L"] = round(ms_1L * 43.0, 3)

            results["e_sweep"][cfg_name][f"E{E}"] = entry
            print(
                f"[E-SWEEP] {cfg_name} E={E:3d}: m3={entry['m3_us_1L']:6.2f}us ({entry['m3_ms_43L']:5.2f}ms/43L) | "
                f"m6={entry['m6_us_1L']:6.2f}us ({entry['m6_ms_43L']:5.2f}ms/43L)",
                flush=True,
            )
            del weights
            torch.npu.empty_cache()

    # Part 2: L2-Cold (multi-layer unrolled graph with active footprint >> 192 MiB L2) vs L2-Hot (single layer)
    # 6 distinct active experts per layer:
    #   tp1_w8a8: 144 MiB/layer -> 12 layers = 1.73 GiB active >> 192 MiB L2
    #   tp1_w4a8:  72 MiB/layer -> 16 layers = 1.15 GiB active >> 192 MiB L2
    #   tp2_w8a8:  72 MiB/layer -> 16 layers = 1.15 GiB active >> 192 MiB L2
    #   tp2_w4a8:  36 MiB/layer -> 24 layers = 0.86 GiB active >> 192 MiB L2
    for cfg_name, I, prec, E, n_layers in [
        ("tp1_w8a8_E32", 2048, "w8a8", 32, 12),
        ("tp1_w4a8_E72", 2048, "w4a8", 72, 16),
        ("tp2_w8a8_E64", 1024, "w8a8", 64, 16),
        ("tp2_w4a8_E160", 1024, "w4a8", 160, 20),
    ]:
        torch.npu.empty_cache()
        x = torch.randn((6, H), dtype=torch.bfloat16, device=device)
        gl = torch.zeros((E,), dtype=torch.int64, device=device)
        stride = max(1, E // 6)
        for idx in range(6):
            gl[(idx * stride) % E] = 1

        layers = [
            make_w8a8_layer(E, H, I, device) if prec == "w8a8" else make_w4a8_layer(E, H, I, device)
            for _ in range(n_layers)
        ]

        if prec == "w8a8":
            fn_hot = lambda: run_w8a8(x, *layers[0], gl)
            def fn_cold():
                y = x
                for lw in layers:
                    y = run_w8a8(y, *lw, gl)
                return y
        else:
            fn_hot = lambda: run_w4a8(x, *layers[0], gl)
            def fn_cold():
                y = x
                for lw in layers:
                    y = run_w4a8(y, *lw, gl)
                return y

        ms_hot_1L = bench_graph_fn(fn_hot, n_warmup=15, n_iters=80)
        ms_cold_NL = bench_graph_fn(fn_cold, n_warmup=10, n_iters=30)
        ms_cold_1L = ms_cold_NL / n_layers

        rec = {
            "E": E,
            "n_layers_unrolled": n_layers,
            "hot_us_1L": round(ms_hot_1L * 1000.0, 2),
            "hot_ms_43L": round(ms_hot_1L * 43.0, 3),
            "cold_us_1L": round(ms_cold_1L * 1000.0, 2),
            "cold_ms_43L": round(ms_cold_1L * 43.0, 3),
            "cold_over_hot_ratio": round(ms_cold_1L / ms_hot_1L, 3),
        }
        results["l2_cold_vs_hot"][cfg_name] = rec
        print(
            f"[L2 COLD vs HOT] {cfg_name} ({n_layers}L): hot={rec['hot_us_1L']}us ({rec['hot_ms_43L']}ms/43L) "
            f"vs cold={rec['cold_us_1L']}us ({rec['cold_ms_43L']}ms/43L), ratio={rec['cold_over_hot_ratio']}x",
            flush=True,
        )
        del layers
        torch.npu.empty_cache()

    out_path.write_text(json.dumps(results, indent=2))
    print(f"[STAGE 0 COMPLETE] saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()

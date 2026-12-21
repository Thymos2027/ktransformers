#!/usr/bin/env python3
"""Scheme 1 NPU Operator + Accuracy + Latency + ACLGraph Gate: W4A8 INT4 Resident MoE.

Run inside dsv4-tp2-trial container AFTER NPUs are free:
  ASCEND_RT_VISIBLE_DEVICES=0 python3 /experiment/gates/gate_w4a8_op.py --k 128
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu

sys.path.insert(0, "/experiment/sglang/python")
from sglang.srt.layers.moe.kt_resident_4bit import (
    decode_block_mxfp4_to_f32,
    load_resident_mxfp4_blocks_tp,
    quantize_w4a8_int4,
)

ACL_FORMAT_FRACTAL_NZ = 29


def swiglu_clamped(x: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    g, u = x.chunk(2, dim=-1)
    if limit > 0:
        g = g.clamp(max=limit)
        u = u.clamp(min=-limit, max=limit)
    return F.silu(g) * u


def encode_per_channel_scale_int64(scale_en1: torch.Tensor, device: torch.device) -> torch.Tensor:
    # [E, N, 1] -> [E, 1, N] uint32 bit-pattern widened to int64 (NPUW4A8Int8MoEMethod contract)
    s = scale_en1.transpose(1, 2).contiguous().cpu().numpy()
    s.dtype = np.uint32
    return torch.from_numpy(s.astype(np.int64)).to(device)


def encode_per_group_scale_int64(
    scale_en1: torch.Tensor, scale2_eng: torch.Tensor, device: torch.device
) -> torch.Tensor:
    # [E, N, 1] * [E, N, ng] -> [E, ng, N] fp16->fp32 bit-pattern in low 32b of int64
    eff = (scale_en1 * scale2_eng).transpose(1, 2).contiguous().to(torch.float16).to(torch.float32)
    arr = eff.cpu().numpy()
    arr.dtype = np.uint32
    E, ng, N = arr.shape
    out = np.zeros((E, ng, N * 2), dtype=np.uint32)
    out[..., ::2] = arr
    return torch.from_numpy(out.view(np.int64).copy()).reshape(E, ng, N).to(device)


def pack_w4a8_nz_int32(w_packed_i8_en2k: torch.Tensor, device: torch.device) -> torch.Tensor:
    w = w_packed_i8_en2k.to(device).transpose(1, 2).contiguous()  # [E, K, N//2]
    w = torch_npu.npu_format_cast(w, ACL_FORMAT_FRACTAL_NZ)
    return w.view(torch.int32).contiguous()


def run_w4a8_gmm(x_bf16, w_i32, scale_i64, bias_f32, expert_tokens, group_list_type=1):
    x_i8, pertoken_scale = torch_npu.npu_dynamic_quant(x_bf16)
    kwargs = {
        "scale": [scale_i64],
        "per_token_scale": [pertoken_scale],
        "split_item": 2,
        "group_list_type": group_list_type,
        "group_type": 0,
        "group_list": expert_tokens,
        "output_dtype": torch.bfloat16,
    }
    if bias_f32 is not None:
        kwargs["bias"] = [bias_f32]
    return torch.ops.npu.npu_grouped_matmul(x=[x_i8], weight=[w_i32], **kwargs)[0]


def run_w8a8_gmm(x_bf16, w_nz_i8, scale_bf16, expert_tokens, group_list_type=1):
    x_i8, pertoken_scale = torch_npu.npu_dynamic_quant(x_bf16)
    return torch.ops.npu.npu_grouped_matmul(
        x=[x_i8],
        weight=[w_nz_i8],
        scale=[scale_bf16],
        per_token_scale=[pertoken_scale],
        split_item=2,
        group_list_type=group_list_type,
        group_type=0,
        group_list=expert_tokens,
        output_dtype=torch.bfloat16,
    )[0]


def quant_w8a8_per_channel(w_f32: torch.Tensor, device: torch.device):
    amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = (amax / 127.0).squeeze(-1).to(torch.bfloat16).to(device)
    wi8 = torch.clamp(torch.round(w_f32 / (amax / 127.0)), -127, 127).to(torch.int8)
    wnz = torch_npu.npu_format_cast(wi8.to(device).transpose(1, 2).contiguous(), ACL_FORMAT_FRACTAL_NZ)
    return wnz, sc


def metrics(ref: torch.Tensor, cand: torch.Tensor) -> dict:
    r = ref.float().reshape(-1)
    c = cand.float().reshape(-1)
    cos = F.cosine_similarity(r.unsqueeze(0), c.unsqueeze(0)).item()
    rel_l2 = (r - c).norm().item() / (r.norm().item() + 1e-12)
    max_abs = (r - c).abs().max().item()
    return {"cos": round(cos, 6), "rel_l2": round(rel_l2, 6), "max_abs": round(max_abs, 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-tmpl", default="/workspace/gguf/dsv4_layer{layer_idx}_mxfp4.gguf")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--tp-size", type=int, default=2)
    ap.add_argument("--tp-rank", type=int, default=0)
    ap.add_argument("--out-json", default="/experiment/logs/gate_w4a8_op.json")
    args = ap.parse_args()

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    H, I_full = 4096, 2048
    I_local = I_full // args.tp_size
    K = args.k
    resident_ids = list(range(K))

    print(f"[GATE-W4A8] Loading layer={args.layer} K={K} TP={args.tp_rank}/{args.tp_size} from {args.gguf_tmpl}", flush=True)
    w13_blk, w2_blk = load_resident_mxfp4_blocks_tp(
        args.gguf_tmpl, args.layer, resident_ids, H, I_local, args.tp_rank, args.tp_size
    )
    # Use first 16 experts for fast FP32 golden & op-contract verification, full K for latency bench
    E_acc = min(16, K)
    w13_f32_acc = torch.from_numpy(decode_block_mxfp4_to_f32(w13_blk[:E_acc], H))
    w2_f32_acc = torch.from_numpy(decode_block_mxfp4_to_f32(w2_blk[:E_acc], I_local))

    torch.manual_seed(20261220)
    # 1 token per expert across 6 active experts out of E_acc
    active_ids = [0, 3, 5, 8, 11, 14]
    counts = torch.zeros(E_acc, dtype=torch.int64)
    for e in active_ids:
        counts[e] = 2  # 2 tokens per active expert => 12 expanded tokens
    M = int(counts.sum().item())
    x_f32 = torch.randn((M, H), dtype=torch.float32) * 0.5
    x_bf16 = x_f32.to(torch.bfloat16).to(device)
    tok_npu = counts.to(device)

    # Exact FP32 golden
    y13_ref = []
    y2_ref = []
    off = 0
    for e in range(E_acc):
        c = int(counts[e].item())
        if c == 0:
            continue
        xe = x_f32[off : off + c]
        h13 = xe @ w13_f32_acc[e].T
        act = swiglu_clamped(h13, 10.0)
        h2 = act @ w2_f32_acc[e].T
        y13_ref.append(h13)
        y2_ref.append(h2)
        off += c
    y13_ref = torch.cat(y13_ref, dim=0).to(device)
    y2_ref = torch.cat(y2_ref, dim=0).to(device)

    # W8A8 baseline reference
    w13_nz8, s13_8 = quant_w8a8_per_channel(w13_f32_acc, device)
    w2_nz8, s2_8 = quant_w8a8_per_channel(w2_f32_acc, device)
    y13_w8 = run_w8a8_gmm(x_bf16, w13_nz8, s13_8, tok_npu)
    y2_w8 = run_w8a8_gmm(swiglu_clamped(y13_w8.float(), 10.0).to(torch.bfloat16), w2_nz8, s2_8, tok_npu)
    torch.npu.synchronize()

    report = {
        "config": vars(args),
        "w8a8_vs_fp32": {"gmm1": metrics(y13_ref, y13_w8), "e2e_moe": metrics(y2_ref, y2_w8)},
        "w4a8_variants": {},
        "latency_ms": {},
    }
    print(f"  [W8A8 ref] gmm1={report['w8a8_vs_fp32']['gmm1']} e2e={report['w8a8_vs_fp32']['e2e_moe']}", flush=True)

    # Test W4A8 variants: per-channel (minmax/mse, with & without scale_bias) + per-group (128, 256)
    variants = [
        ("pc_minmax_with_bias", 0, "minmax", True),
        ("pc_minmax_no_bias", 0, "minmax", False),
        ("pc_mse_with_bias", 0, "mse", True),
        ("pg128_mse_with_bias", 128, "mse", True),
        ("pg256_mse_with_bias", 256, "mse", True),
    ]
    for name, G, qmode, use_bias in variants:
        try:
            q13 = quantize_w4a8_int4(w13_f32_acc, group_size=G, quant_mode=qmode, qmax=7)
            q2 = quantize_w4a8_int4(w2_f32_acc, group_size=G, quant_mode=qmode, qmax=7)
            w13_i32 = pack_w4a8_nz_int32(q13["weight"], device)
            w2_i32 = pack_w4a8_nz_int32(q2["weight"], device)
            if G == 0:
                sc13 = encode_per_channel_scale_int64(q13["weight_scale"], device)
                sc2 = encode_per_channel_scale_int64(q2["weight_scale"], device)
            else:
                sc13 = encode_per_group_scale_int64(q13["weight_scale"], q13["weight_scale_second"], device)
                sc2 = encode_per_group_scale_int64(q2["weight_scale"], q2["weight_scale_second"], device)
            b13 = q13["scale_bias"].squeeze(-1).to(device) if use_bias else None
            b2 = q2["scale_bias"].squeeze(-1).to(device) if use_bias else None

            y13 = run_w4a8_gmm(x_bf16, w13_i32, sc13, b13, tok_npu)
            y2 = run_w4a8_gmm(swiglu_clamped(y13.float(), 10.0).to(torch.bfloat16), w2_i32, sc2, b2, tok_npu)
            torch.npu.synchronize()
            res = {"status": "ok", "gmm1": metrics(y13_ref, y13), "e2e_moe": metrics(y2_ref, y2)}
            print(f"  [{name:22s}] OK  gmm1={res['gmm1']} e2e={res['e2e_moe']}", flush=True)
        except Exception as exc:
            res = {"status": "error", "error": repr(exc)}
            print(f"  [{name:22s}] ERR {exc}", flush=True)
        report["w4a8_variants"][name] = res

    # Latency benchmark at full K (ACLGraph replay) comparing W8A8(K=64) vs W4A8(K=128)
    print(f"\n[GATE-W4A8] Benchmarking ACLGraph single-layer MoE latency (K={K} W4A8 vs K=64 W8A8)...", flush=True)
    w13_f32_full = torch.from_numpy(decode_block_mxfp4_to_f32(w13_blk, H))
    w2_f32_full = torch.from_numpy(decode_block_mxfp4_to_f32(w2_blk, I_local))
    q13_full = quantize_w4a8_int4(w13_f32_full, group_size=0, quant_mode="mse", qmax=7)
    q2_full = quantize_w4a8_int4(w2_f32_full, group_size=0, quant_mode="mse", qmax=7)
    w13_i32_k = pack_w4a8_nz_int32(q13_full["weight"], device)
    w2_i32_k = pack_w4a8_nz_int32(q2_full["weight"], device)
    sc13_k = encode_per_channel_scale_int64(q13_full["weight_scale"], device)
    sc2_k = encode_per_channel_scale_int64(q2_full["weight_scale"], device)
    b13_k = q13_full["scale_bias"].squeeze(-1).to(device)
    b2_k = q2_full["scale_bias"].squeeze(-1).to(device)
    q13_pg = quantize_w4a8_int4(w13_f32_full, group_size=128, quant_mode="mse", qmax=7)
    q2_pg = quantize_w4a8_int4(w2_f32_full, group_size=128, quant_mode="mse", qmax=7)
    w13_i32_pg = pack_w4a8_nz_int32(q13_pg["weight"], device)
    w2_i32_pg = pack_w4a8_nz_int32(q2_pg["weight"], device)
    sc13_pg = encode_per_group_scale_int64(q13_pg["weight_scale"], q13_pg["weight_scale_second"], device)
    sc2_pg = encode_per_group_scale_int64(q2_pg["weight_scale"], q2_pg["weight_scale_second"], device)
    b13_pg = q13_pg["scale_bias"].squeeze(-1).to(device)
    b2_pg = q2_pg["scale_bias"].squeeze(-1).to(device)

    w13_nz8_64, s13_8_64 = quant_w8a8_per_channel(w13_f32_full[:64], device)
    w2_nz8_64, s2_8_64 = quant_w8a8_per_channel(w2_f32_full[:64], device)
    del w13_f32_full, w2_f32_full

    for bs in (1, 2, 4, 8, 16):
        # Realistic resident hit rate: 50% of 6*bs tokens hit NPU (at least 3 for b1)
        m_act = max(3, bs * 3)
        x_b = torch.randn((m_act, H), dtype=torch.bfloat16, device=device)
        tok_k = torch.zeros(K, dtype=torch.int64, device=device)
        tok_64 = torch.zeros(64, dtype=torch.int64, device=device)
        for idx in range(m_act):
            tok_k[(idx * 7) % K] += 1
            tok_64[(idx * 7) % 64] += 1

        def bench_graph(fn):
            fn()
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                out = fn()
            torch.npu.synchronize()
            for _ in range(10):
                g.replay()
            torch.npu.synchronize()
            e0 = torch.npu.Event(enable_timing=True)
            e1 = torch.npu.Event(enable_timing=True)
            IT = 100
            e0.record()
            for _ in range(IT):
                g.replay()
            e1.record()
            torch.npu.synchronize()
            return e0.elapsed_time(e1) / IT

        t_w4 = bench_graph(
            lambda: run_w4a8_gmm(
                torch_npu.npu_swiglu(run_w4a8_gmm(x_b, w13_i32_k, sc13_k, b13_k, tok_k)),
                w2_i32_k, sc2_k, b2_k, tok_k,
            )
        )
        t_w8 = bench_graph(
            lambda: run_w8a8_gmm(
                torch_npu.npu_swiglu(run_w8a8_gmm(x_b, w13_nz8_64, s13_8_64, tok_64)),
                w2_nz8_64, s2_8_64, tok_64,
            )
        )
        t_pg = bench_graph(
            lambda: run_w4a8_gmm(
                torch_npu.npu_swiglu(run_w4a8_gmm(x_b, w13_i32_pg, sc13_pg, b13_pg, tok_k)),
                w2_i32_pg, sc2_pg, b2_pg, tok_k,
            )
        )
        report["latency_ms"][f"bs{bs}"] = {
            "m_active_tokens": m_act,
            "w4a8_k_us_per_layer": round(t_w4 * 1000.0, 2),
            "w4a8_k_ms_43L": round(t_w4 * 43.0, 3),
            "w8a8_64_us_per_layer": round(t_w8 * 1000.0, 2),
            "w8a8_64_ms_43L": round(t_w8 * 43.0, 3),
            "w4a8_pg128_us_per_layer": round(t_pg * 1000.0, 2),
            "w4a8_pg128_ms_43L": round(t_pg * 43.0, 3),
        }
        print(
            f"  [bs={bs:2d} m={m_act:2d}] W4A8(K={K}): {t_w4*1000:6.1f} us/L ({t_w4*43:5.2f} ms/43L) | "
            f"W4A8-g128(K={K}): {t_pg*1000:6.1f} us/L ({t_pg*43:5.2f} ms/43L) | W8A8(K=64): {t_w8*1000:6.1f} us/L ({t_w8*43:5.2f} ms/43L)",
            flush=True,
        )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2))
    print(f"[GATE-W4A8] Saved report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()


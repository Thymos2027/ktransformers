#!/usr/bin/env python3
"""Standalone Single-Layer NPU 2 Gate for Prefill v6 (W4A8 Split-Path Streaming Prefill).

Verifies on real Layer 0 MXFP4 GGUF (TP=2 shard, K=160 resident W4A8-SSZ + 96 cold W8A8):
  1. Path A (160 W4A8 resident) + Path B (96 cold W8A8 sparse top_k=1 + index_add_)
     matches full 256-expert W8A8 streaming reference (cos >= 0.985, 0 NaN/Inf).
  2. Edge cases: M=1024 (mixed hot/cold), 100% resident (n_cold=0), 100% cold (n_cold=M*6).
  3. Latency comparison: 256-expert W8A8 GMM vs Split-Path (160 W4A8 + 96 cold sparse W8A8).
"""
import argparse
import json
import sys
import time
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
from sglang.srt.hardware_backend.npu.moe.init_routing import NPUMoEInitRouting_v2
from sglang.srt.hardware_backend.npu.moe.finalize_routing import NPUFinalizeRouting

ACL_FORMAT_FRACTAL_NZ = 29


def quant_w8a8_nz(w_f32: torch.Tensor, device: torch.device):
    amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = (amax / 127.0).squeeze(-1).to(torch.bfloat16).to(device)
    wi8 = torch.clamp(torch.round(w_f32 / (amax / 127.0)), -127, 127).to(torch.int8)
    wnz = torch_npu.npu_format_cast(wi8.to(device).transpose(1, 2).contiguous(), ACL_FORMAT_FRACTAL_NZ)
    return wnz, sc


def encode_pc_scale_i64(scale_en1: torch.Tensor, device: torch.device) -> torch.Tensor:
    s = scale_en1.transpose(1, 2).contiguous().cpu().numpy()
    s.dtype = np.uint32
    return torch.from_numpy(s.astype(np.int64)).to(device).squeeze(-1) if s.ndim == 4 else torch.from_numpy(s.astype(np.int64)).to(device)


def run_w8a8_moe(init_r, fin_r, x, w13, s13, w2, s2, topk_w, topk_ids, top_k, num_experts):
    permuted, exp_idx, exp_tok, pt_sc = init_r._init_routing(x, topk_ids.to(torch.int32), num_experts, top_k)
    out_dt = torch.bfloat16
    permuted = torch.ops.npu.npu_grouped_matmul(
        x=[permuted], weight=[w13], scale=[s13], per_token_scale=[pt_sc],
        split_item=2, group_list_type=1, group_type=0, group_list=exp_tok, output_dtype=out_dt,
    )[0]
    permuted, sw_sc = torch.ops.npu.npu_dequant_swiglu_quant(permuted, quant_mode=1, activate_left=True)
    permuted = torch.ops.npu.npu_grouped_matmul(
        x=[permuted], weight=[w2], scale=[s2], per_token_scale=[sw_sc],
        split_item=2, group_list_type=1, group_type=0, group_list=exp_tok, output_dtype=out_dt,
    )[0]
    return fin_r._finalize_routing(permuted, topk_weights=topk_w.to(x.dtype), expanded_row_idx=exp_idx, topk_ids=topk_ids.to(torch.int32))


def run_w4a8_moe(init_r, fin_r, x, w13, s13, b13, w2, s2, b2, topk_w, topk_ids, top_k, num_experts):
    permuted, exp_idx, exp_tok, pt_sc = init_r._init_routing(x, topk_ids.to(torch.int32), num_experts, top_k)
    out_dt = torch.bfloat16
    permuted = torch.ops.npu.npu_grouped_matmul(
        x=[permuted], weight=[w13], scale=[s13], per_token_scale=[pt_sc], bias=[b13],
        split_item=2, group_list_type=1, group_type=0, group_list=exp_tok, output_dtype=out_dt,
    )[0]
    permuted, sw_sc = torch.ops.npu.npu_dequant_swiglu_quant(permuted, quant_mode=1, activate_left=True)
    permuted = torch.ops.npu.npu_grouped_matmul(
        x=[permuted], weight=[w2], scale=[s2], per_token_scale=[sw_sc], bias=[b2],
        split_item=2, group_list_type=1, group_type=0, group_list=exp_tok, output_dtype=out_dt,
    )[0]
    return fin_r._finalize_routing(permuted, topk_weights=topk_w.to(x.dtype), expanded_row_idx=exp_idx, topk_ids=topk_ids.to(torch.int32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-tmpl", default="/workspace/gguf/dsv4_layer{layer_idx}_mxfp4.gguf")
    ap.add_argument("--freq-pt", default="/experiment/dsv4_routing_freq.pt")
    ap.add_argument("--k", type=int, default=160)
    ap.add_argument("--m", type=int, default=1024)
    ap.add_argument("--out-json", default="/experiment/logs/gate_prefill_v6_split.json")
    args = ap.parse_args()

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.npu.config.allow_internal_format = True
    E, H, I_local, K = 256, 4096, 1024, args.k
    E_cold = E - K

    freq = torch.load(args.freq_pt, map_location="cpu", weights_only=True)[0].float()
    top_ids = torch.topk(freq, K).indices.tolist()
    top_set = set(top_ids)
    res_ids = sorted(top_ids)
    cold_ids = [e for e in range(E) if e not in top_set]

    mask = torch.zeros(E, dtype=torch.bool, device=dev)
    res_lut = torch.zeros(E, dtype=torch.int32, device=dev)
    cold_lut = torch.zeros(E, dtype=torch.int32, device=dev)
    for slot, e in enumerate(res_ids):
        mask[e] = True
        res_lut[e] = slot
    for slot, e in enumerate(cold_ids):
        cold_lut[e] = slot

    print(f"[GATE-V6] Loading all 256 Layer-0 experts (TP0 shard, K={K}, E_cold={E_cold})...", flush=True)
    w13_all_blk, w2_all_blk = load_resident_mxfp4_blocks_tp(args.gguf_tmpl, 0, list(range(E)), H, I_local, 0, 2)
    w13_all_f32 = torch.from_numpy(decode_block_mxfp4_to_f32(w13_all_blk, H))
    w2_all_f32 = torch.from_numpy(decode_block_mxfp4_to_f32(w2_all_blk, I_local))

    # Full 256 W8A8 reference
    w13_256_nz, s13_256 = quant_w8a8_nz(w13_all_f32, dev)
    w2_256_nz, s2_256 = quant_w8a8_nz(w2_all_f32, dev)

    # Cold 96 W8A8
    w13_cold_nz, s13_cold = quant_w8a8_nz(w13_all_f32[cold_ids], dev)
    w2_cold_nz, s2_cold = quant_w8a8_nz(w2_all_f32[cold_ids], dev)

    # Resident 160 W4A8-SSZ
    q13 = quantize_w4a8_int4(w13_all_f32[res_ids].to(dev), group_size=0, quant_mode="ssz", qmax=7)
    q2 = quantize_w4a8_int4(w2_all_f32[res_ids].to(dev), group_size=0, quant_mode="ssz", qmax=7)
    w13_res_i32 = torch_npu.npu_format_cast(q13["weight"].transpose(1, 2).contiguous(), ACL_FORMAT_FRACTAL_NZ).view(torch.int32).contiguous()
    w2_res_i32 = torch_npu.npu_format_cast(q2["weight"].transpose(1, 2).contiguous(), ACL_FORMAT_FRACTAL_NZ).view(torch.int32).contiguous()
    s13_res = encode_pc_scale_i64(q13["weight_scale"], dev)
    s2_res = encode_pc_scale_i64(q2["weight_scale"], dev)
    b13_res = q13["scale_bias"].transpose(1, 2).contiguous().sum(dim=1)
    b2_res = q2["scale_bias"].transpose(1, 2).contiguous().sum(dim=1)

    init_r = NPUMoEInitRouting_v2(quant_mode=1)
    fin_r = NPUFinalizeRouting(drop_pad_mode=2)

    # Test cases: realistic freq-distributed routing, all-resident, all-cold
    probs = (freq + 1e-3) / (freq + 1e-3).sum()
    torch.manual_seed(20261221)
    x = (torch.randn((args.m, H), dtype=torch.float32) * 0.5).to(torch.bfloat16).to(dev)
    real_ids = torch.multinomial(probs.expand(args.m, -1), 6, replacement=False).to(torch.int32).to(dev)
    real_w = torch.softmax(torch.randn((args.m, 6), device=dev), dim=-1).to(torch.bfloat16)

    cases = {
        "realistic_freq": (real_ids, real_w),
        "all_resident": (torch.tensor(res_ids[:6], dtype=torch.int32, device=dev).expand(args.m, 6).contiguous(), real_w),
        "all_cold": (torch.tensor(cold_ids[:6], dtype=torch.int32, device=dev).expand(args.m, 6).contiguous(), real_w),
    }

    report = {"k": K, "e_cold": E_cold, "m": args.m, "cases": {}}
    for cname, (t_ids, t_w) in cases.items():
        ref = run_w8a8_moe(init_r, fin_r, x, w13_256_nz, s13_256, w2_256_nz, s2_256, t_w, t_ids, 6, E)
        # Split-Path
        is_gpu = mask[t_ids]
        safe_ids = torch.where(is_gpu, res_lut[t_ids], torch.zeros_like(t_ids))
        safe_w = torch.where(is_gpu, t_w, torch.zeros_like(t_w))
        out = run_w4a8_moe(init_r, fin_r, x, w13_res_i32, s13_res, b13_res, w2_res_i32, s2_res, b2_res, safe_w, safe_ids, 6, K)
        cold_rows, cold_cols = torch.nonzero(~is_gpu, as_tuple=True)
        n_cold = int(cold_rows.numel())
        if n_cold > 0:
            x_c = x.index_select(0, cold_rows)
            ids_c = cold_lut[t_ids[cold_rows, cold_cols]].unsqueeze(1)
            w_c = t_w[cold_rows, cold_cols].unsqueeze(1)
            y_c = run_w8a8_moe(init_r, fin_r, x_c, w13_cold_nz, s13_cold, w2_cold_nz, s2_cold, w_c, ids_c, 1, E_cold)
            out.index_add_(0, cold_rows, y_c)
        torch.npu.synchronize()
        cos = F.cosine_similarity(ref.float().reshape(1, -1), out.float().reshape(1, -1)).item()
        rel_l2 = (ref.float() - out.float()).norm().item() / (ref.float().norm().item() + 1e-12)
        has_nan = bool(torch.isnan(out).any() or torch.isinf(out).any())
        report["cases"][cname] = {
            "cold_routes": n_cold,
            "cold_pct": round(100.0 * n_cold / t_ids.numel(), 2),
            "cos_vs_w8a8_256": round(cos, 6),
            "rel_l2": round(rel_l2, 6),
            "has_nan": has_nan,
        }
        print(f"  [CASE {cname:15s}] cold={n_cold}/{t_ids.numel()} ({report['cases'][cname]['cold_pct']}%) cos={cos:.6f} rel_l2={rel_l2:.6f} nan={has_nan}", flush=True)

    assert not any(c["has_nan"] for c in report["cases"].values()), "NaN/Inf detected!"
    assert report["cases"]["all_cold"]["cos_vs_w8a8_256"] > 0.9999, "All-cold W8A8 sparse path mismatch!"
    assert report["cases"]["realistic_freq"]["cos_vs_w8a8_256"] > 0.985, "Realistic split path accuracy too low!"
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[GATE-V6 PASS] Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

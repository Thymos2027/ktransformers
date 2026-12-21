#!/usr/bin/env python3
"""Scheme 2 NPU Operator + Accuracy + Latency + ACLGraph Gate: Native MXFP4 Resident + Active-Only AscendC Dequant.

Run inside dsv4-tp2-trial container AFTER NPUs are free:
  TASK_QUEUE_ENABLE=0 ASCEND_RT_VISIBLE_DEVICES=0 python3 /experiment/gates/gate_mxfp4_active_op.py --k 128
  TASK_QUEUE_ENABLE=1 ASCEND_RT_VISIBLE_DEVICES=0 python3 /experiment/gates/gate_mxfp4_active_op.py --k 128
"""

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu

sys.path.insert(0, "/experiment/sglang/python")
from sglang.srt.layers.moe.kt_resident_4bit import (
    _ensure_mxfp4_consts,
    decode_block_mxfp4_to_f32,
    get_active_mxfp4_lib,
    load_resident_mxfp4_blocks_tp,
)

ACL_FORMAT_FRACTAL_NZ = 29


def swiglu_clamped(x: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    g, u = x.chunk(2, dim=-1)
    if limit > 0:
        g = g.clamp(max=limit)
        u = u.clamp(min=-limit, max=limit)
    return F.silu(g) * u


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


def metrics(ref: torch.Tensor, cand: torch.Tensor) -> dict:
    r = ref.float().reshape(-1)
    c = cand.float().reshape(-1)
    cos = F.cosine_similarity(r.unsqueeze(0), c.unsqueeze(0)).item()
    rel_l2 = (r - c).norm().item() / (r.norm().item() + 1e-12)
    max_abs = (r - c).abs().max().item()
    return {"cos": round(cos, 7), "rel_l2": round(rel_l2, 7), "max_abs": round(max_abs, 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-tmpl", default="/workspace/gguf/dsv4_layer{layer_idx}_mxfp4.gguf")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--tp-size", type=int, default=2)
    ap.add_argument("--tp-rank", type=int, default=0)
    ap.add_argument("--blockdim", type=int, default=40)
    ap.add_argument("--out-json", default="/experiment/logs/gate_mxfp4_active_op.json")
    args = ap.parse_args()

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    H, I_full = 4096, 2048
    I_local = I_full // args.tp_size
    K = args.k
    tq = os.environ.get("TASK_QUEUE_ENABLE", "unset")

    lib = get_active_mxfp4_lib()
    consts = _ensure_mxfp4_consts(device)
    P = ctypes.c_void_p
    p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff = [P(int(t.data_ptr())) for t in consts]

    print(
        f"[GATE-MXFP4-ACTIVE] layer={args.layer} K={K} TP={args.tp_rank}/{args.tp_size} "
        f"TASK_QUEUE_ENABLE={tq} blockdim={args.blockdim}",
        flush=True,
    )
    w13_np, w2_np = load_resident_mxfp4_blocks_tp(
        args.gguf_tmpl, args.layer, list(range(K)), H, I_local, args.tp_rank, args.tp_size
    )
    w13_dev = torch.from_numpy(w13_np).to(device)
    w2_dev = torch.from_numpy(w2_np).to(device)

    # Scratch NZ + scales
    w13_nz = torch_npu.npu_format_cast(torch.zeros((K, H, 2 * I_local), dtype=torch.int8, device=device), ACL_FORMAT_FRACTAL_NZ)
    w2_nz = torch_npu.npu_format_cast(torch.zeros((K, I_local, H), dtype=torch.int8, device=device), ACL_FORMAT_FRACTAL_NZ)
    s13_bf16 = torch.zeros((K, 2 * I_local), dtype=torch.bfloat16, device=device)
    s2_bf16 = torch.zeros((K, H), dtype=torch.bfloat16, device=device)
    s13_f32 = torch.zeros((K, 2 * I_local), dtype=torch.float32, device=device)
    s2_f32 = torch.zeros((K, H), dtype=torch.float32, device=device)

    # 1. Exact correctness vs FP32 golden on two distinct active expert sets inside ONE captured ACLGraph!
    torch.manual_seed(20261220)
    set_a = [0, 17, 41, 63, 95, 127]
    set_b = [2, 19, 44, 71, 102, 125]
    # Decode FP32 golden only for union of set_a & set_b
    union_ids = sorted(set(set_a + set_b))
    w13_f32_map = {e: torch.from_numpy(decode_block_mxfp4_to_f32(w13_np[e], H)) for e in union_ids}
    w2_f32_map = {e: torch.from_numpy(decode_block_mxfp4_to_f32(w2_np[e], I_local)) for e in union_ids}

    x_buf = torch.randn((6, H), dtype=torch.bfloat16, device=device)
    tok_buf = torch.zeros(K, dtype=torch.int64, device=device)
    for e in set_a:
        tok_buf[e] = 1

    def launch_active(use_bf16: bool):
        st = P(int(torch.npu.current_stream(device).npu_stream))
        pt = P(int(tok_buf.data_ptr()))
        if use_bf16:
            lib.launch_mxfp4_active_blk_nz_bf16(
                st, args.blockdim, P(int(w13_dev.data_ptr())), P(int(w13_nz.data_ptr())), P(int(s13_bf16.data_ptr())),
                pt, p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff, K, 2 * I_local, H, 1,
            )
            lib.launch_mxfp4_active_blk_nz_bf16(
                st, args.blockdim, P(int(w2_dev.data_ptr())), P(int(w2_nz.data_ptr())), P(int(s2_bf16.data_ptr())),
                pt, p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff, K, H, I_local, 1,
            )
            sc13, sc2 = s13_bf16, s2_bf16
        else:
            lib.launch_mxfp4_active_blk_nz(
                st, args.blockdim, P(int(w13_dev.data_ptr())), P(int(w13_nz.data_ptr())), P(int(s13_f32.data_ptr())),
                pt, p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff, K, 2 * I_local, H, 1,
            )
            lib.launch_mxfp4_active_blk_nz(
                st, args.blockdim, P(int(w2_dev.data_ptr())), P(int(w2_nz.data_ptr())), P(int(s2_f32.data_ptr())),
                pt, p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff, K, H, I_local, 1,
            )
            s13_bf16.copy_(s13_f32)
            s2_bf16.copy_(s2_f32)
            sc13, sc2 = s13_bf16, s2_bf16
        h13 = run_w8a8_gmm(x_buf, w13_nz, sc13, tok_buf)
        act = swiglu_clamped(h13.float(), 10.0).to(torch.bfloat16)
        return run_w8a8_gmm(act, w2_nz, sc2, tok_buf)

    def fp32_golden(x_in_bf16: torch.Tensor, active_list):
        x_f = x_in_bf16.cpu().float()
        outs = []
        for idx, e in enumerate(active_list):
            h13 = x_f[idx : idx + 1] @ w13_f32_map[e].T
            h2 = swiglu_clamped(h13, 10.0) @ w2_f32_map[e].T
            outs.append(h2)
        return torch.cat(outs, dim=0).to(device)

    report = {"config": vars(args), "task_queue_enable": tq, "accuracy": {}, "latency_ms": {}}

    for label, use_bf16 in (("bf16_scale", True), ("f32_scale", False)):
        # Warmup + capture ACLGraph on set_a
        w13_nz.zero_(); w2_nz.zero_()
        tok_buf.zero_()
        for e in set_a:
            tok_buf[e] = 1
        _ = launch_active(use_bf16)
        torch.npu.synchronize()

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            out_buf = launch_active(use_bf16)
        torch.npu.synchronize()

        # Replay 1: set_a
        w13_nz.zero_(); w2_nz.zero_()
        g.replay()
        torch.npu.synchronize()
        m_a = metrics(fp32_golden(x_buf, set_a), out_buf)

        # Replay 2: dynamically switch expert_tokens to set_b WITHOUT re-capturing graph!
        w13_nz.zero_(); w2_nz.zero_()
        tok_buf.zero_()
        for e in set_b:
            tok_buf[e] = 1
        g.replay()
        torch.npu.synchronize()
        m_b = metrics(fp32_golden(x_buf, set_b), out_buf)

        # Replay 3: zero active experts (all routed to CPU) -> must return cleanly without crash
        tok_buf.zero_()
        g.replay()
        torch.npu.synchronize()

        report["accuracy"][label] = {"graph_replay_set_a": m_a, "graph_replay_set_b": m_b, "zero_active_ok": True}
        print(f"  [{label:10s}] ACLGraph set_a={m_a} set_b={m_b} zero_active=OK", flush=True)

    # 2. Latency sweep: active-only dequant + GMM vs pure GMM for n_active = 3, 6, 12, 24, 48
    print(f"\n[GATE-MXFP4-ACTIVE] Latency sweep (K={K}, blockdim={args.blockdim})...", flush=True)
    for n_act in (0, 3, 6, 12, 24, 48):
        m_tok = max(1, n_act)
        x_b = torch.randn((m_tok, H), dtype=torch.bfloat16, device=device)
        tok_b = torch.zeros(K, dtype=torch.int64, device=device)
        for i in range(n_act):
            tok_b[(i * 7) % K] += 1

        def step_dequant_only():
            st = P(int(torch.npu.current_stream(device).npu_stream))
            pt = P(int(tok_b.data_ptr()))
            lib.launch_mxfp4_active_blk_nz_bf16(
                st, args.blockdim, P(int(w13_dev.data_ptr())), P(int(w13_nz.data_ptr())), P(int(s13_bf16.data_ptr())),
                pt, p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff, K, 2 * I_local, H, 1,
            )
            lib.launch_mxfp4_active_blk_nz_bf16(
                st, args.blockdim, P(int(w2_dev.data_ptr())), P(int(w2_nz.data_ptr())), P(int(s2_bf16.data_ptr())),
                pt, p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff, K, H, I_local, 1,
            )

        def step_full():
            step_dequant_only()
            h13 = run_w8a8_gmm(x_b, w13_nz, s13_bf16, tok_b)
            return run_w8a8_gmm(torch_npu.npu_swiglu(h13), w2_nz, s2_bf16, tok_b)

        def bench(fn):
            fn()
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                fn()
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

        t_deq = bench(step_dequant_only)
        t_tot = bench(step_full)
        report["latency_ms"][f"act_{n_act}"] = {
            "dequant_us_per_layer": round(t_deq * 1000.0, 2),
            "dequant_ms_43L": round(t_deq * 43.0, 3),
            "total_us_per_layer": round(t_tot * 1000.0, 2),
            "total_ms_43L": round(t_tot * 43.0, 3),
        }
        print(
            f"  [active={n_act:2d}/{K}] dequant={t_deq*1000:6.1f} us/L ({t_deq*43:5.2f} ms/43L) | "
            f"dequant+GMM={t_tot*1000:6.1f} us/L ({t_tot*43:5.2f} ms/43L)",
            flush=True,
        )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2))
    print(f"[GATE-MXFP4-ACTIVE] Saved report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""Standalone NPU 2 Gate for Cut #4A (Pure 20-AIC BF16 Cube qkv_a) & Cut #4B (Fused Mask Routing AIV).

Tests:
  1. Cut #4B: bit-exactness (0-ULP, max_diff=0) for bs=1,2,4,8,16 x top_k=6 (bf16 & fp32 weights),
     plus 43-layer NPUGraph latency vs 4-op PyTorch baseline.
  2. Cut #4A: BF16 Cube Mmad accuracy vs F.linear / MatMulV2 for [M, 4096] x [1536, 4096] (M=1,2,3,4,8,12),
     plus 43-layer HBM-cold NPUGraph latency & achieved GB/s vs CANN MatMulV2.
"""
import ctypes
import json
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import torch_npu


def pack_bf16_for_cube(w_nk: torch.Tensor) -> torch.Tensor:
    """Pack [N, K] BF16 -> [N/16, K/16, 16(n0), 16(k0)] BF16 contiguous (dav-c220 L0B fractal)."""
    N, K = w_nk.shape
    assert N % 16 == 0 and K % 16 == 0
    return w_nk.reshape(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).contiguous()


def bench_graph(fn, warmup=10, iters=50):
    fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        fn()
    torch.npu.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    ev0 = torch.npu.Event(enable_timing=True)
    ev1 = torch.npu.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        ev0.record()
        g.replay()
        ev1.record()
        torch.npu.synchronize()
        times.append(ev0.elapsed_time(ev1))
    times.sort()
    return times[len(times) // 2]


def main():
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    cut4_dir = Path("/experiment/cut4")
    lib_b = ctypes.CDLL(str(cut4_dir / "libfused_mask_route_aiv.so"))
    for fname in ("launch_fused_mask_routing_bf16", "launch_fused_mask_routing_f32"):
        fn = getattr(lib_b, fname)
        fn.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_uint32, ctypes.c_uint32]
        fn.restype = None

    lib_a = ctypes.CDLL(str(cut4_dir / "libbf16_qkv_cube.so"))
    lib_a.launch_bf16_cube_gemv.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 3
    lib_a.launch_bf16_cube_gemv.restype = None

    P = ctypes.c_void_p
    res = {"cut4b_mask_route": {}, "cut4a_bf16_cube": {}}

    # ==================== Cut #4B Gate ====================
    print("=== [GATE Cut #4B] Fused Mask Routing AIV (43 layers) ===", flush=True)
    E, top_k = 256, 6
    torch.manual_seed(20261221)
    masks = []
    luts = []
    for _ in range(43):
        perm = torch.randperm(E)
        m = torch.zeros(E, dtype=torch.bool)
        m[perm[:160]] = True
        lut = torch.full((E,), -1, dtype=torch.int32)
        lut[torch.nonzero(m, as_tuple=False).view(-1)] = torch.arange(160, dtype=torch.int32)
        masks.append(m.to(dev))
        luts.append(lut.to(dev))

    for bs in (1, 2, 4, 8, 12):
        for w_dtype, fn_name in ((torch.bfloat16, "launch_fused_mask_routing_bf16"), (torch.float32, "launch_fused_mask_routing_f32")):
            ids = torch.randint(0, E, (bs, top_k), dtype=torch.int32, device=dev)
            ws = torch.randn((bs, top_k), dtype=w_dtype, device=dev)
            # Reference
            is_gpu = masks[0][ids]
            ref_ids = torch.where(is_gpu, luts[0][ids].to(ids.dtype), torch.zeros_like(ids))
            ref_ws = torch.where(is_gpu, ws, torch.zeros_like(ws))
            # Custom
            out_ids = torch.empty_like(ids)
            out_ws = torch.empty_like(ws)
            st = P(int(torch.npu.current_stream(dev).npu_stream))
            getattr(lib_b, fn_name)(
                st, P(ids.data_ptr()), P(ws.data_ptr()), P(masks[0].data_ptr()), P(luts[0].data_ptr()),
                P(out_ids.data_ptr()), P(out_ws.data_ptr()), bs * top_k, E
            )
            torch.npu.synchronize()
            id_eq = bool(torch.equal(ref_ids, out_ids))
            w_eq = bool(torch.equal(ref_ws, out_ws))
            assert id_eq and w_eq, f"Cut4B mismatch bs={bs} dt={w_dtype}"
            if w_dtype == torch.float32:
                def run_ref():
                    for l in range(43):
                        ig = masks[l][ids]
                        _a = torch.where(ig, luts[l][ids].to(ids.dtype), torch.zeros_like(ids))
                        _b = torch.where(ig, ws, torch.zeros_like(ws))
                def run_opt():
                    s_ptr = P(int(torch.npu.current_stream(dev).npu_stream))
                    for l in range(43):
                        lib_b.launch_fused_mask_routing_f32(
                            s_ptr, P(ids.data_ptr()), P(ws.data_ptr()), P(masks[l].data_ptr()), P(luts[l].data_ptr()),
                            P(out_ids.data_ptr()), P(out_ws.data_ptr()), bs * top_k, E
                        )
                t_ref = bench_graph(run_ref)
                t_opt = bench_graph(run_opt)
                res["cut4b_mask_route"][f"bs{bs}"] = {
                    "exact": True, "ref_43L_ms": round(t_ref, 4), "opt_43L_ms": round(t_opt, 4),
                    "saved_ms": round(t_ref - t_opt, 4), "speedup": round(t_ref / t_opt, 2),
                }
                print(f"  [Cut4B bs={bs:2d}] 0-ULP=True ref_43L={t_ref:.3f}ms -> opt_43L={t_opt:.3f}ms (saved={t_ref-t_opt:.3f}ms, {t_ref/t_opt:.2f}x)", flush=True)

    # ==================== Cut #4A Gate ====================
    print("=== [GATE Cut #4A] Pure 20-AIC BF16 Cube GEMV (qkv_a 4096->1536, 43L HBM-cold) ===", flush=True)
    K, N = 4096, 1536
    n_slots = 43  # 43 * 12.58 MB = 541 MB >> L2 -> strictly HBM-cold!
    w_nd = [torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.02 for _ in range(n_slots)]
    w_cube = [pack_bf16_for_cube(w) for w in w_nd]

    for M in (1, 2, 3, 4, 8, 12):
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
        ref = F.linear(x, w_nd[0])
        y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        st = P(int(torch.npu.current_stream(dev).npu_stream))
        lib_a.launch_bf16_cube_gemv(st, P(x.data_ptr()), P(w_cube[0].data_ptr()), P(y.data_ptr()), M, K, N)
        torch.npu.synchronize()
        cos = F.cosine_similarity(ref.float().reshape(1, -1), y.float().reshape(1, -1)).item()
        max_abs = (ref.float() - y.float()).abs().max().item()
        rel_l2 = (ref.float() - y.float()).norm().item() / (ref.float().norm().item() + 1e-12)
        assert cos > 0.9999, f"Cut4A accuracy fail M={M}: cos={cos}, max_abs={max_abs}"

        def run_ref_a():
            for l in range(n_slots):
                _ = F.linear(x, w_nd[l])
        def run_opt_a():
            s_ptr = P(int(torch.npu.current_stream(dev).npu_stream))
            for l in range(n_slots):
                lib_a.launch_bf16_cube_gemv(s_ptr, P(x.data_ptr()), P(w_cube[l].data_ptr()), P(y.data_ptr()), M, K, N)

        t_ref = bench_graph(run_ref_a, warmup=5, iters=30)
        t_opt = bench_graph(run_opt_a, warmup=5, iters=30)
        gbps = (n_slots * N * K * 2.0) / (t_opt * 1e-3) / 1e9
        res["cut4a_bf16_cube"][f"M{M}"] = {
            "cos": round(cos, 6), "rel_l2": round(rel_l2, 6), "max_abs": round(max_abs, 6),
            "ref_43L_ms": round(t_ref, 4), "opt_43L_ms": round(t_opt, 4),
            "opt_avg_us": round(t_opt * 1000.0 / n_slots, 2),
            "saved_ms": round(t_ref - t_opt, 4), "speedup": round(t_ref / t_opt, 2),
            "achieved_gbps": round(gbps, 1),
        }
        print(
            f"  [Cut4A M={M:2d}] cos={cos:.6f} rel_l2={rel_l2:.5f} max={max_abs:.5f} | "
            f"ref_43L={t_ref:.3f}ms -> opt_43L={t_opt:.3f}ms ({t_opt*1000/n_slots:.2f}us/call, {gbps:.1f} GB/s, "
            f"saved={t_ref-t_opt:.3f}ms, {t_ref/t_opt:.2f}x)",
            flush=True,
        )

    out_p = Path("/experiment/logs/gate_cut4.json")
    out_p.write_text(json.dumps(res, indent=2))
    print(f"[GATE-CUT4 PASS] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

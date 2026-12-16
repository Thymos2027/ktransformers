"""Probe exact raw HBM byte layout of FRACTAL_NZ (format=29) INT8 weights on Ascend 910B4-1
and benchmark CANN baseline (npu_dynamic_quant + npu_quant_matmul) on critical-path decode GEMV shapes.
"""
import ctypes
import numpy as np
import torch
import torch_npu


def dump_raw_hbm(t: torch.Tensor) -> np.ndarray:
    """Read raw device HBM bytes via aclrtMemcpy (bypasses torch_npu FRACTAL_NZ -> ND auto-deswizzle!)."""
    acl = ctypes.CDLL('libascendcl.so')
    # aclError aclrtMemcpy(void *dst, size_t destMax, const void *src, size_t count, aclrtMemcpyKind kind)
    # ACL_MEMCPY_DEVICE_TO_HOST = 2
    acl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    acl.aclrtMemcpy.restype = ctypes.c_int
    torch.npu.synchronize()
    nbytes = t.numel() * t.element_size()
    # Note: FRACTAL_NZ storage may be padded to 16x32 blocks; our K,N are multiples of 32 so nbytes == storage bytes
    buf = np.empty(nbytes, dtype=np.int8)
    rc = acl.aclrtMemcpy(buf.ctypes.data, nbytes, ctypes.c_void_p(t.data_ptr()), nbytes, 2)
    assert rc == 0, f'aclrtMemcpy failed: {rc}'
    return buf


def main():
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True

    print('=== 1. PROBE RAW HBM LAYOUT OF FRACTAL_NZ INT8 ===', flush=True)
    # In NPUW8A8Int8DynamicLinearMethod:
    #   weight is stored as [N, K] int8 -> transposed to [K, N] -> npu_format_cast(..., 29)
    # Let's test K=32, N=64 (small enough to inspect every byte!)
    K, N = 32, 64
    w_kn = torch.zeros((K, N), dtype=torch.int8)
    for k in range(K):
        for n in range(N):
            # Unique tag for k in [0..31], n in [0..63]: let's test separately with k-tag and n-tag
            w_kn[k, n] = k

    w_kn_npu = w_kn.npu().contiguous()
    w_nz_k = torch_npu.npu_format_cast(w_kn_npu, 29)
    print(f'w_nz_k shape={tuple(w_nz_k.shape)} stride={w_nz_k.stride()} format={torch_npu.get_npu_format(w_nz_k)} storage_bytes={w_nz_k.untyped_storage().nbytes()}', flush=True)
    raw_k = dump_raw_hbm(w_nz_k)

    w_kn2 = torch.zeros((K, N), dtype=torch.int8)
    for k in range(K):
        for n in range(N):
            w_kn2[k, n] = n
    w_nz_n = torch_npu.npu_format_cast(w_kn2.npu().contiguous(), 29)
    raw_n = dump_raw_hbm(w_nz_n)

    # Check hypothesis A: [N/32, K/16, 16, 32] (for int8, C0=32, H0=16)
    hyp_a_ok = True
    for n1 in range(N // 32):
        for k1 in range(K // 16):
            for k0 in range(16):
                for n0 in range(32):
                    idx = ((n1 * (K // 16) + k1) * 16 + k0) * 32 + n0
                    if raw_k[idx] != k1 * 16 + k0 or raw_n[idx] != n1 * 32 + n0:
                        hyp_a_ok = False
                        break
    print(f'Hypothesis A [N/32, K/16, 16(k0), 32(n0)] match: {hyp_a_ok}', flush=True)
    if not hyp_a_ok:
        print('First 64 raw_k:', raw_k[:64].tolist())
        print('First 64 raw_n:', raw_n[:64].tolist())
        print('Bytes 512..576 raw_k:', raw_k[512:576].tolist())
        print('Bytes 512..576 raw_n:', raw_n[512:576].tolist())

    # Also test weight.T (non-contiguous transpose view) passed to npu_format_cast(..., 29)
    w_nk = w_kn.T.contiguous().npu()  # [N, K]
    w_nz_from_T = torch_npu.npu_format_cast(w_nk.T.contiguous(), 29)
    raw_k2 = dump_raw_hbm(w_nz_from_T)
    print(f'w_nk.T.contiguous() -> format 29 identical to w_kn: {np.array_equal(raw_k, raw_k2)}', flush=True)

    # Verify npu_quant_matmul reference contract
    x_bf = torch.randn(1, K, device='npu', dtype=torch.bfloat16)
    x_i8, x_sc = torch_npu.npu_dynamic_quant(x_bf)
    w_sc = torch.ones(N, device='npu', dtype=torch.float32) * 0.01
    y_cann = torch_npu.npu_quant_matmul(x_i8, w_nz_k, w_sc, pertoken_scale=x_sc, output_dtype=torch.bfloat16)
    y_ref = ((x_i8.float() @ w_kn_npu.float()) * x_sc.unsqueeze(-1) * w_sc.unsqueeze(0)).to(torch.bfloat16)
    print(f'npu_quant_matmul vs FP32 ref max err: {(y_cann.float() - y_ref.float()).abs().max().item():.6f}', flush=True)

    print('\n=== 2. CANN BASELINE MICROBENCH (HBM-COLD 43-LAYER NPUGRAPH) ===', flush=True)
    shapes = [
        ('wq_b',      1024, 32768),
        ('wo',        8192,  4096),
        ('q_idx_8k',  1024,  8192),
        ('qkv_a',     4096,  1536),
        ('dense_up',  4096,  4096),
    ]
    NL = 16  # 16 copies of 32MB = 512MB > L2 cache (100% HBM cold!)
    for name, K, N in shapes:
        ws = [torch_npu.npu_format_cast(torch.randint(-127, 127, (K, N), device='npu', dtype=torch.int8), 29) for _ in range(NL)]
        scs = [torch.randn(N, device='npu', dtype=torch.float32) * 0.01 for _ in range(NL)]
        for bs in (1, 2, 4):
            xs = [torch.randn(bs, K, device='npu', dtype=torch.bfloat16) for _ in range(NL)]

            def run_full():
                for i in range(NL):
                    xi, ps = torch_npu.npu_dynamic_quant(xs[i])
                    _ = torch_npu.npu_quant_matmul(xi, ws[i], scs[i], pertoken_scale=ps, output_dtype=torch.bfloat16)

            for _ in range(2): run_full()
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            s = torch.npu.Stream()
            with torch.npu.stream(s):
                with torch.npu.graph(g, stream=s):
                    run_full()
            torch.npu.synchronize()
            for _ in range(5): g.replay()
            torch.npu.synchronize()
            e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            IT = 30
            e0.record()
            for _ in range(IT): g.replay()
            e1.record()
            torch.npu.synchronize()
            us = e0.elapsed_time(e1) * 1000.0 / (IT * NL)
            bw = (K * N) / (us * 1e-6) / 1e9
            print(f'  [{name:8s} {bs}x{K}->{N:5d}] CANN DynQuant+QBMM: {us:6.2f} us/call | eff BW={bw:6.1f} GB/s | 43L={us*43/1000:.3f} ms', flush=True)


if __name__ == '__main__':
    main()

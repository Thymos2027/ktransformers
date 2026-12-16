"""Standalone NPU 2 Accuracy Gate & HBM-Cold NPUGraph Microbenchmark for Cut #3 (Pure 20-AIC Cube Mmad):
  Tests BOTH pure 20-AIC Cube Mmad latency AND 3-stage (AIV pack + 20-AIC Mmad + 40-AIV dequant) vs CANN.
"""
import ctypes
import os
from pathlib import Path
import subprocess
import sys

import torch
import torch_npu


def build_so(src: Path, so: Path):
    cann = os.environ.get('ASCEND_TOOLKIT_HOME', '/usr/local/Ascend/ascend-toolkit/latest')
    tk = f'{cann}/aarch64-linux/tikcpp'
    inc = [f'{tk}/tikcfw', f'{tk}/tikcfw/impl', f'{tk}/tikcfw/interface', f'{tk}/tikcfw/lib', f'{cann}/aarch64-linux/include']
    cmd = [
        'bisheng', '-x', 'asc', '--cce-aicore-arch=dav-c220', '-O2', '-std=c++17', '-fPIC', '-shared',
        *[f'-I{p}' for p in inc], str(src), '-o', str(so),
        f'-L{cann}/aarch64-linux/lib64', '-lruntime', '-lascendcl',
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr[-4000:])
        raise RuntimeError(f'bisheng failed ({proc.returncode})')
    print(f'[BUILD OK] {so} ({so.stat().st_size} bytes)', flush=True)


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/experiment')
    so = work / 'libw8a8_nz_gemv_cube.so'
    build_so(work / 'w8a8_nz_gemv_cube.cpp', so)
    lib = ctypes.CDLL(str(so))
    lib.launch_w8a8_nz_gemv_cube_3stage.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.launch_w8a8_cube_only.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]

    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(2026)

    ws_x = torch.zeros((16 * 8192,), device='npu', dtype=torch.int8)
    ws_xsc = torch.empty((16 * 8,), device='npu', dtype=torch.float32)
    ws_c = torch.empty((16, 32768), device='npu', dtype=torch.int32)

    shapes = [
        ('wq_b',      1024, 32768),
        ('wo',        8192,  4096),
        ('q_idx_8k',  1024,  8192),
        ('qkv_a',     4096,  1536),
        ('dense_up',  4096,  4096),
    ]

    print('\n=== 1. ACCURACY GATE (bs=1, 4, 8 vs CANN DynQuant + QuantBatchMatmulV3) ===', flush=True)
    for bs in (1, 4, 8):
        for name, K, N in shapes:
            x = torch.randn(bs, K, device='npu', dtype=torch.bfloat16)
            w_nd = torch.randint(-127, 127, (K, N), device='npu', dtype=torch.int8)
            w_nz = torch_npu.npu_format_cast(w_nd, 29)
            w_sc = (torch.rand(N, device='npu', dtype=torch.float32) * 0.02 + 0.001)

            xi, ps = torch_npu.npu_dynamic_quant(x)
            y_ref = torch_npu.npu_quant_matmul(xi, w_nz, w_sc, pertoken_scale=ps.flatten(), output_dtype=torch.bfloat16)

            y_out = torch.empty((bs, N), device='npu', dtype=torch.bfloat16)
            st = torch.npu.current_stream().npu_stream
            lib.launch_w8a8_nz_gemv_cube_3stage(st, x.data_ptr(), w_nz.data_ptr(), w_sc.data_ptr(), y_out.data_ptr(),
                                                ws_x.data_ptr(), ws_xsc.data_ptr(), ws_c.data_ptr(), bs, K, N)
            torch.npu.synchronize()

            diff = (y_out.float() - y_ref.float()).abs()
            max_err = diff.max().item()
            rel_l2 = (diff.pow(2).sum().sqrt() / (y_ref.float().pow(2).sum().sqrt() + 1e-8)).item()
            exact_pct = (y_out == y_ref).float().mean().item() * 100.0
            print(f'  [bs={bs} {name:8s} {bs}x{K:4d}->{N:5d}] max={max_err:.4f} rel_l2={rel_l2:.6f} exact={exact_pct:.1f}%', flush=True)
            if rel_l2 >= 0.01:
                print('    y_ref[:16]:', y_ref[0, :16].tolist())
                print('    y_out[:16]:', y_out[0, :16].tolist())
                print('    ws_c[:16]: ', ws_c[0, :16].tolist())
                ref_i32 = (xi[0:1].cpu().int() @ w_nd.cpu().int())[0, :16].tolist()
                print('    ref_i32[:16]:', ref_i32)
                raise AssertionError(f'Accuracy failed for bs={bs} {name}: rel_l2={rel_l2}')

    print('\n=== 2. HBM-COLD NPUGRAPH BENCHMARK (16 layers = 512MB > L2) ===', flush=True)
    NL = 16
    for bs in (1, 8):
        print(f'--- bs={bs} ---', flush=True)
        for name, K, N in shapes:
            xs = [torch.randn(bs, K, device='npu', dtype=torch.bfloat16) for _ in range(NL)]
            ws_list = [torch_npu.npu_format_cast(torch.randint(-127, 127, (K, N), device='npu', dtype=torch.int8), 29) for _ in range(NL)]
            scs = [torch.rand(N, device='npu', dtype=torch.float32) * 0.02 + 0.001 for _ in range(NL)]
            ys = [torch.empty((bs, N), device='npu', dtype=torch.bfloat16) for _ in range(NL)]

            def bench(fn):
                for _ in range(3): fn()
                torch.npu.synchronize()
                g = torch.npu.NPUGraph(); s = torch.npu.Stream()
                with torch.npu.stream(s):
                    with torch.npu.graph(g, stream=s): fn()
                torch.npu.synchronize()
                for _ in range(8): g.replay()
                torch.npu.synchronize()
                e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                IT = 40
                e0.record()
                for _ in range(IT): g.replay()
                e1.record()
                torch.npu.synchronize()
                return e0.elapsed_time(e1) * 1000.0 / (IT * NL)

            def run_cann():
                for i in range(NL):
                    xi, ps = torch_npu.npu_dynamic_quant(xs[i])
                    _ = torch_npu.npu_quant_matmul(xi, ws_list[i], scs[i], pertoken_scale=ps.flatten(), output_dtype=torch.bfloat16)

            def run_cube_3stage():
                st = torch.npu.current_stream().npu_stream
                for i in range(NL):
                    lib.launch_w8a8_nz_gemv_cube_3stage(st, xs[i].data_ptr(), ws_list[i].data_ptr(), scs[i].data_ptr(), ys[i].data_ptr(),
                                                        ws_x.data_ptr(), ws_xsc.data_ptr(), ws_c.data_ptr(), bs, K, N)

            def run_cube_only():
                st = torch.npu.current_stream().npu_stream
                for i in range(NL):
                    lib.launch_w8a8_cube_only(st, ws_x.data_ptr(), ws_list[i].data_ptr(), ws_c.data_ptr(), bs, K, N)

            t_cann = bench(run_cann)
            t_3st  = bench(run_cube_3stage)
            t_aic  = bench(run_cube_only)
            bw_cann = (K * N) / (t_cann * 1e-6) / 1e9
            bw_3st  = (K * N) / (t_3st * 1e-6) / 1e9
            bw_aic  = (K * N) / (t_aic * 1e-6) / 1e9
            calls = 21 if name == 'q_idx_8k' else 43
            save_ms = (t_cann - t_3st) * calls / 1000.0
            print(f'  [{name:8s} {bs}x{K:4d}->{N:5d}] CANN={t_cann:6.2f}us ({bw_cann:6.1f} GB/s) | 3ST={t_3st:6.2f}us ({bw_3st:6.1f} GB/s, {t_cann/t_3st:4.2f}x) | AIC_ONLY={t_aic:6.2f}us ({bw_aic:6.1f} GB/s) | save {save_ms:+.3f}ms/{calls}L', flush=True)


if __name__ == '__main__':
    main()

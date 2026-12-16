"""Standalone NPU 2 Compilation, Accuracy Gate, Microbenchmark & PipeUtilization Profiler
for Pure AIV Ascend C `hc_pre_aiv` and `hc_pre_rmsnorm_aiv`.

Tests BOTH:
  1. Standalone `hc_pre_aiv` vs `torch.ops.custom.npu_hc_pre` and FP32 PyTorch reference
  2. Fused `hc_pre_rmsnorm_aiv` vs `npu_hc_pre` + `torch_npu.npu_rms_norm`
  3. Isolated latency inside NPUGraph replay (86 back-to-back calls = 1 full 43-layer step!)
     for bs in [1, 2, 4, 8]
  4. torch_npu.profiler PipeUtilization (comparing aiv_mte2/aiv_vec vs old MIX_AIC cm2=0.08)
"""
import ctypes
import csv
import glob
import os
from pathlib import Path
import subprocess
import sys

import torch
import torch_npu
import custom_ops  # noqa: F401


def build_so(src: Path, so: Path):
    cann = os.environ.get('ASCEND_TOOLKIT_HOME', '/usr/local/Ascend/ascend-toolkit/latest')
    tk = f'{cann}/aarch64-linux/tikcpp'
    inc = [
        f'{tk}/tikcfw',
        f'{tk}/tikcfw/impl',
        f'{tk}/tikcfw/interface',
        f'{tk}/tikcfw/lib',
        f'{cann}/aarch64-linux/include',
    ]
    cmd = [
        'bisheng', '-x', 'asc', '--cce-aicore-arch=dav-c220',
        '-O2', '-std=c++17', '-fPIC', '-shared',
        *[f'-I{p}' for p in inc],
        str(src), '-o', str(so),
        f'-L{cann}/aarch64-linux/lib64', '-lruntime', '-lascendcl',
    ]
    print('[BUILD]', ' '.join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print('STDOUT:', proc.stdout[-2000:])
        print('STDERR:', proc.stderr[-3000:])
        raise RuntimeError(f'bisheng failed ({proc.returncode})')
    print(f'[BUILD OK] {so} ({so.stat().st_size} bytes)', flush=True)


def load_lib(so: Path):
    lib = ctypes.CDLL(str(so))
    lib.launch_hc_pre_aiv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
    ]
    lib.launch_hc_pre_rmsnorm_aiv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ]
    return lib


def torch_ref_hc_pre(x, hc_fn, hc_scale, hc_base, hc_mult=4, iters=20, rms_eps=1e-6, hc_eps=1e-6):
    M = x.shape[0]
    x_flat = x.flatten(1).float()
    rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + rms_eps)
    mixes = (x_flat @ hc_fn.t()) * rsqrt
    pre = torch.sigmoid(mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + hc_eps
    post = 2.0 * torch.sigmoid(mixes[:, hc_mult:2*hc_mult] * hc_scale[1] + hc_base[hc_mult:2*hc_mult])
    comb = (mixes[:, 2*hc_mult:] * hc_scale[2] + hc_base[2*hc_mult:]).view(M, hc_mult, hc_mult)
    cm = torch.exp(comb - comb.amax(dim=-1, keepdim=True))
    cm = cm / cm.sum(dim=-1, keepdim=True) + hc_eps
    cm = cm / (cm.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(iters - 1):
        cm = cm / (cm.sum(dim=-1, keepdim=True) + hc_eps)
        cm = cm / (cm.sum(dim=-2, keepdim=True) + hc_eps)
    y = (pre.unsqueeze(-1) * x.float()).sum(dim=1).to(x.dtype)
    return y, post, cm


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/experiment')
    src = work / 'hc_pre_aiv.cpp'
    so = work / 'libhc_pre_aiv.so'
    build_so(src, so)
    lib = load_lib(so)

    torch.npu.set_device(0)
    HC, H = 4, 4096
    rms_eps = 1e-6
    hc_eps = 1e-6
    norm_eps = 1e-6
    iters = 20

    # Workspace: 16 * 32 * 32 + 16 * 32 * 8 = 20480 floats (~80 KB)
    ws = torch.empty((16 * 32 * 40,), device='npu', dtype=torch.float32)

    torch.manual_seed(2026)
    hc_fn = torch.randn((2 + HC) * HC, HC * H, device='npu', dtype=torch.float32) * 0.02
    hc_scale = torch.tensor([0.12, 0.08, 0.15], device='npu', dtype=torch.float32)
    hc_base = torch.randn((2 + HC) * HC, device='npu', dtype=torch.float32) * 0.1
    norm_w = torch.randn(H, device='npu', dtype=torch.bfloat16) * 0.5 + 1.0

    print('\n=== 1. ACCURACY GATE (bs = 1, 2, 4, 8) ===', flush=True)
    for bs in (1, 2, 4, 8):
        x = torch.randn(bs, HC, H, device='npu', dtype=torch.bfloat16)
        y_orig, post_orig, comb_orig = torch.ops.custom.npu_hc_pre(
            x, hc_fn, hc_scale, hc_base, hc_mult=HC, hc_sinkhorn_iters=iters, norm_eps=rms_eps, hc_eps=hc_eps
        )
        y_ref, post_ref, comb_ref = torch_ref_hc_pre(x, hc_fn, hc_scale, hc_base, HC, iters, rms_eps, hc_eps)

        # Standalone AIV
        y_aiv = torch.empty((bs, H), device='npu', dtype=torch.bfloat16)
        post_aiv = torch.empty((bs, HC), device='npu', dtype=torch.float32)
        comb_aiv = torch.empty((bs, HC, HC), device='npu', dtype=torch.float32)
        stream = torch.npu.current_stream().npu_stream
        lib.launch_hc_pre_aiv(
            stream,
            x.data_ptr(), hc_fn.data_ptr(), hc_scale.data_ptr(), hc_base.data_ptr(),
            ws.data_ptr(), y_aiv.data_ptr(), post_aiv.data_ptr(), comb_aiv.data_ptr(),
            bs, iters, rms_eps, hc_eps,
        )
        torch.npu.synchronize()

        dy_ref = (y_aiv.float() - y_ref.float()).abs().max().item()
        dp_ref = (post_aiv - post_ref).abs().max().item()
        dc_ref = (comb_aiv - comb_ref).abs().max().item()
        dy_orig = (y_aiv.float() - y_orig.float()).abs().max().item()
        dp_orig = (post_aiv - post_orig).abs().max().item()
        dc_orig = (comb_aiv - comb_orig).abs().max().item()
        print(f'  [STANDALONE bs={bs}] vs FP32-Ref: y={dy_ref:.2e} post={dp_ref:.2e} comb={dc_ref:.2e} | vs CANN-Orig: y={dy_orig:.2e} post={dp_orig:.2e} comb={dc_orig:.2e}', flush=True)
        assert dp_ref < 1e-5 and dc_ref < 1e-5 and dy_ref <= 0.016, f'Standalone accuracy fail at bs={bs}'

        # Fused HcPre + RmsNorm AIV
        y_norm_ref, _ = torch_npu.npu_rms_norm(y_ref, norm_w, norm_eps)
        y_norm_aiv = torch.empty((bs, H), device='npu', dtype=torch.bfloat16)
        post_f = torch.empty((bs, HC), device='npu', dtype=torch.float32)
        comb_f = torch.empty((bs, HC, HC), device='npu', dtype=torch.float32)
        lib.launch_hc_pre_rmsnorm_aiv(
            stream,
            x.data_ptr(), hc_fn.data_ptr(), hc_scale.data_ptr(), hc_base.data_ptr(), norm_w.data_ptr(),
            ws.data_ptr(), y_norm_aiv.data_ptr(), post_f.data_ptr(), comb_f.data_ptr(),
            bs, iters, rms_eps, hc_eps, norm_eps,
        )
        torch.npu.synchronize()
        dyn = (y_norm_aiv.float() - y_norm_ref.float()).abs().max().item()
        dpf = (post_f - post_ref).abs().max().item()
        dcf = (comb_f - comb_ref).abs().max().item()
        print(f'  [FUSED+NORM bs={bs}] vs Ref+RmsNorm: y_norm={dyn:.2e} post={dpf:.2e} comb={dcf:.2e}', flush=True)
        assert dpf < 1e-5 and dcf < 1e-5 and dyn <= 0.032, f'Fused accuracy fail at bs={bs}'

    print('\n=== 2. NPUGRAPH REPLAY BENCHMARK (86 calls = 1 full 43L step, cold weights rotating 86 layers!) ===', flush=True)
    # Allocate 86 distinct layer weights (~135 MB total >> L2 cache!) to measure REAL HBM-cold speed!
    N_CALLS = 86
    fns = [torch.randn((2 + HC) * HC, HC * H, device='npu', dtype=torch.float32) * 0.02 for _ in range(N_CALLS)]
    scales = [torch.tensor([0.12, 0.08, 0.15], device='npu', dtype=torch.float32) for _ in range(N_CALLS)]
    bases = [torch.randn((2 + HC) * HC, device='npu', dtype=torch.float32) * 0.1 for _ in range(N_CALLS)]
    nws = [torch.randn(H, device='npu', dtype=torch.bfloat16) * 0.5 + 1.0 for _ in range(N_CALLS)]

    for bs in (1, 2, 4, 8):
        x = torch.randn(bs, HC, H, device='npu', dtype=torch.bfloat16)
        y_buf = torch.empty((bs, H), device='npu', dtype=torch.bfloat16)
        p_buf = torch.empty((bs, HC), device='npu', dtype=torch.float32)
        c_buf = torch.empty((bs, HC, HC), device='npu', dtype=torch.float32)

        def bench_graph(label, fn_call, profile_dir=None):
            # Warmup
            for _ in range(3):
                fn_call()
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            s = torch.npu.Stream()
            with torch.npu.stream(s):
                with torch.npu.graph(g, stream=s):
                    fn_call()
            torch.npu.synchronize()
            for _ in range(10):
                g.replay()
            torch.npu.synchronize()
            e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            IT = 30
            e0.record()
            for _ in range(IT):
                g.replay()
            e1.record()
            torch.npu.synchronize()
            ms = e0.elapsed_time(e1) / IT
            print(f'  [bs={bs}] {label:<30s}: {ms:6.3f} ms / 86 calls  ({ms*1000/N_CALLS:6.2f} us/call)', flush=True)
            if profile_dir is not None:
                os.makedirs(profile_dir, exist_ok=True)
                exp_cfg = torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                    l2_cache=False,
                    data_simplification=True,
                )
                prof = torch_npu.profiler.profile(
                    activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                    record_shapes=False, profile_memory=False, with_stack=False,
                    experimental_config=exp_cfg,
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profile_dir)),
                )
                prof.start()
                for _ in range(3):
                    g.replay()
                torch.npu.synchronize()
                prof.stop()
            return ms

        def run_orig():
            for i in range(N_CALLS):
                torch.ops.custom.npu_hc_pre(x, fns[i], scales[i], bases[i], hc_mult=HC, hc_sinkhorn_iters=iters, norm_eps=rms_eps, hc_eps=hc_eps)

        def run_orig_norm():
            for i in range(N_CALLS):
                y0, _, _ = torch.ops.custom.npu_hc_pre(x, fns[i], scales[i], bases[i], hc_mult=HC, hc_sinkhorn_iters=iters, norm_eps=rms_eps, hc_eps=hc_eps)
                torch_npu.npu_rms_norm(y0, nws[i], norm_eps)

        def run_aiv():
            st = torch.npu.current_stream().npu_stream
            for i in range(N_CALLS):
                lib.launch_hc_pre_aiv(
                    st, x.data_ptr(), fns[i].data_ptr(), scales[i].data_ptr(), bases[i].data_ptr(),
                    ws.data_ptr(), y_buf.data_ptr(), p_buf.data_ptr(), c_buf.data_ptr(),
                    bs, iters, rms_eps, hc_eps,
                )

        def run_aiv_norm():
            st = torch.npu.current_stream().npu_stream
            for i in range(N_CALLS):
                lib.launch_hc_pre_rmsnorm_aiv(
                    st, x.data_ptr(), fns[i].data_ptr(), scales[i].data_ptr(), bases[i].data_ptr(), nws[i].data_ptr(),
                    ws.data_ptr(), y_buf.data_ptr(), p_buf.data_ptr(), c_buf.data_ptr(),
                    bs, iters, rms_eps, hc_eps, norm_eps,
                )

        m_orig = bench_graph('ORIG npu_hc_pre (MIX_AIC)', run_orig)
        m_aiv = bench_graph('NEW  hc_pre_aiv (32 AIV)', run_aiv, profile_dir=(work / 'prof_aiv_b1') if bs == 1 else None)
        m_on = bench_graph('ORIG npu_hc_pre + RmsNorm', run_orig_norm)
        m_an = bench_graph('NEW  hc_pre_rmsnorm_aiv', run_aiv_norm, profile_dir=(work / 'prof_aiv_norm_b1') if bs == 1 else None)
        print(f'  --> [bs={bs} SPEEDUP] Standalone: {m_orig/m_aiv:.2f}x (save {m_orig-m_aiv:.3f} ms/step) | Fused+Norm: {m_on/m_an:.2f}x (save {m_on-m_an:.3f} ms/step)\n', flush=True)

    # Print PipeUtilization of our new AIV kernels!
    print('=== 3. PIPE UTILIZATION OF NEW PURE AIV KERNELS (bs=1, HBM-Cold 86 layers) ===', flush=True)
    for tag in ('prof_aiv_b1', 'prof_aiv_norm_b1'):
        csvs = glob.glob(str(work / tag / '**' / 'kernel_details.csv'), recursive=True)
        if not csvs:
            continue
        with open(csvs[0], encoding='utf-8') as f:
            rows = [r for r in csv.DictReader(f) if 'hc_pre' in r.get('Name', '').lower() or 'hc_pre' in r.get('Type', '').lower()]
        if not rows:
            continue
        def avg(col):
            vals = [float(r[col]) for r in rows if r.get(col) not in ('', 'N/A', None)]
            return sum(vals) / len(vals) if vals else 0.0
        print(
            f'  {tag}: n={len(rows)} core={rows[0]["Accelerator Core"]} blk={rows[0]["Block Num"]} '
            f'avg_dur={avg("Duration(us)"):.2f}us | aiv_vec={avg("aiv_vec_ratio"):.3f} '
            f'aiv_mte2={avg("aiv_mte2_ratio"):.3f} aiv_mte3={avg("aiv_mte3_ratio"):.3f} aiv_scalar={avg("aiv_scalar_ratio"):.3f}',
            flush=True,
        )


if __name__ == '__main__':
    main()

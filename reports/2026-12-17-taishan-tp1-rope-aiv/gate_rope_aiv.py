"""Standalone NPU 2 Accuracy Gate & 43-Layer NPUGraph Microbenchmark for Cut #2B:
  - fused_qnorm_partial_rope_aiv (33 AIV blocks) vs npu_rms_norm + inplace_partial_rotary_mul(q) + (kv)
  - partial_rope_64h_aiv (32 AIV blocks) vs inplace_partial_rotary_mul(o) (blk=1/40)
"""
import ctypes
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
    inc = [f'{tk}/tikcfw', f'{tk}/tikcfw/impl', f'{tk}/tikcfw/interface', f'{tk}/tikcfw/lib', f'{cann}/aarch64-linux/include']
    cmd = [
        'bisheng', '-x', 'asc', '--cce-aicore-arch=dav-c220', '-O2', '-std=c++17', '-fPIC', '-shared',
        *[f'-I{p}' for p in inc], str(src), '-o', str(so),
        f'-L{cann}/aarch64-linux/lib64', '-lruntime', '-lascendcl',
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr[-3000:])
        raise RuntimeError(f'bisheng failed ({proc.returncode})')
    print(f'[BUILD OK] {so} ({so.stat().st_size} bytes)', flush=True)


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/experiment')
    so = work / 'libfused_qnorm_rope_aiv.so'
    build_so(work / 'fused_qnorm_rope_aiv.cpp', so)
    lib = ctypes.CDLL(str(so))
    lib.launch_fused_qnorm_partial_rope_aiv.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
    ]
    lib.launch_partial_rope_64h_aiv.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
    ]

    torch.npu.set_device(0)
    torch.manual_seed(2026)
    dummy = torch.ones((512,), device='npu', dtype=torch.bfloat16)
    eps = 1e-6

    print('\n=== 1. ACCURACY GATE (bs = 1, 2, 4, 8) ===', flush=True)
    for bs in (1, 2, 4, 8):
        q0 = torch.randn(bs, 64, 512, device='npu', dtype=torch.bfloat16)
        kv0 = torch.randn(bs, 1, 512, device='npu', dtype=torch.bfloat16)
        angles = torch.randn(bs, 32, device='npu', dtype=torch.float32)
        cos = torch.cos(angles).repeat_interleave(2, dim=-1).to(torch.bfloat16).contiguous()
        sin = torch.sin(angles).repeat_interleave(2, dim=-1).to(torch.bfloat16).contiguous()
        cos4 = cos.view(bs, 1, 1, 64)
        sin4 = sin.view(bs, 1, 1, 64)

        # Reference: CANN npu_rms_norm + inplace_partial_rotary_mul
        q_ref = torch_npu.npu_rms_norm(q0.clone(), dummy, eps)[0]
        kv_ref = kv0.clone()
        torch.ops.custom.inplace_partial_rotary_mul(q_ref.unsqueeze(1), cos4, sin4, rotary_mode='interleave', partial_slice=[448, 512])
        torch.ops.custom.inplace_partial_rotary_mul(kv_ref.unsqueeze(1), cos4, sin4, rotary_mode='interleave', partial_slice=[448, 512])

        # New AIV fused kernel
        q_aiv = q0.clone()
        kv_aiv = kv0.clone()
        st = torch.npu.current_stream().npu_stream
        lib.launch_fused_qnorm_partial_rope_aiv(st, q_aiv.data_ptr(), kv_aiv.data_ptr(), cos.data_ptr(), sin.data_ptr(), bs, 1, eps)
        torch.npu.synchronize()

        dq = (q_aiv.float() - q_ref.float()).abs().max().item()
        dkv = (kv_aiv.float() - kv_ref.float()).abs().max().item()
        q_exact = (q_aiv == q_ref).float().mean().item() * 100.0
        kv_exact = (kv_aiv == kv_ref).float().mean().item() * 100.0

        # Also test inverse/standalone partial_rope_64h_aiv on o
        o_ref = q0.clone()
        o_aiv = q0.clone()
        torch.ops.custom.inplace_partial_rotary_mul(o_ref.unsqueeze(1), cos4, sin4, rotary_mode='interleave', partial_slice=[448, 512])
        lib.launch_partial_rope_64h_aiv(st, o_aiv.data_ptr(), cos.data_ptr(), sin.data_ptr(), bs)
        torch.npu.synchronize()
        do = (o_aiv.float() - o_ref.float()).abs().max().item()
        o_exact = (o_aiv == o_ref).float().mean().item() * 100.0
        print(f'  [bs={bs}] FusedQNormRope: dq={dq:.4f} ({q_exact:.1f}% exact) dkv={dkv:.4f} ({kv_exact:.1f}% exact) | Rope64H: do={do:.4f} ({o_exact:.1f}% exact)', flush=True)
        assert dq <= 0.032 and dkv <= 0.032 and do <= 0.032

    print('\n=== 2. 43-LAYER NPUGRAPH BENCHMARK ===', flush=True)
    NL = 43
    for bs in (1, 8):
        qs = [torch.randn(bs, 64, 512, device='npu', dtype=torch.bfloat16) for _ in range(NL)]
        kvs = [torch.randn(bs, 1, 512, device='npu', dtype=torch.bfloat16) for _ in range(NL)]
        os_ = [torch.randn(bs, 64, 512, device='npu', dtype=torch.bfloat16) for _ in range(NL)]
        angles = torch.randn(bs, 32, device='npu', dtype=torch.float32)
        cos = torch.cos(angles).repeat_interleave(2, dim=-1).to(torch.bfloat16).contiguous()
        sin = torch.sin(angles).repeat_interleave(2, dim=-1).to(torch.bfloat16).contiguous()
        cos4, sin4 = cos.view(bs, 1, 1, 64), sin.view(bs, 1, 1, 64)

        def bench(label, fn):
            for _ in range(3): fn()
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            s = torch.npu.Stream()
            with torch.npu.stream(s):
                with torch.npu.graph(g, stream=s):
                    fn()
            torch.npu.synchronize()
            for _ in range(10): g.replay()
            torch.npu.synchronize()
            e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            IT = 40
            e0.record()
            for _ in range(IT): g.replay()
            e1.record()
            torch.npu.synchronize()
            ms = e0.elapsed_time(e1) / IT
            print(f'  [bs={bs}] {label:<34s}: {ms:6.3f} ms / 43L ({ms*1000/NL:5.2f} us/L)', flush=True)
            return ms

        def run_orig_qkv():
            for i in range(NL):
                q = torch_npu.npu_rms_norm(qs[i], dummy, eps)[0]
                torch.ops.custom.inplace_partial_rotary_mul(q.unsqueeze(1), cos4, sin4, rotary_mode='interleave', partial_slice=[448, 512])
                torch.ops.custom.inplace_partial_rotary_mul(kvs[i].unsqueeze(1), cos4, sin4, rotary_mode='interleave', partial_slice=[448, 512])

        def run_aiv_qkv():
            st = torch.npu.current_stream().npu_stream
            for i in range(NL):
                lib.launch_fused_qnorm_partial_rope_aiv(st, qs[i].data_ptr(), kvs[i].data_ptr(), cos.data_ptr(), sin.data_ptr(), bs, 1, eps)

        def run_orig_o():
            for i in range(NL):
                torch.ops.custom.inplace_partial_rotary_mul(os_[i].unsqueeze(1), cos4, sin4, rotary_mode='interleave', partial_slice=[448, 512])

        def run_aiv_o():
            st = torch.npu.current_stream().npu_stream
            for i in range(NL):
                lib.launch_partial_rope_64h_aiv(st, os_[i].data_ptr(), cos.data_ptr(), sin.data_ptr(), bs)

        m0 = bench('ORIG QNorm+Rope(q)+Rope(kv)', run_orig_qkv)
        m1 = bench('NEW  FusedQNormPartialRope (33AIV)', run_aiv_qkv)
        m2 = bench('ORIG PartialRope(o) (blk=1)', run_orig_o)
        m3 = bench('NEW  PartialRope64H (32AIV)', run_aiv_o)
        print(f'  --> [bs={bs}] QNorm+RoPE: {m0/m1:.2f}x (save {m0-m1:.3f} ms) | O-RoPE: {m2/m3:.2f}x (save {m2-m3:.3f} ms) | Total save: {(m0-m1)+(m2-m3):.3f} ms/step\n', flush=True)


if __name__ == '__main__':
    main()

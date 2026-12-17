"""Quick NPU 2 accuracy gate for TP2 H=32 FusedQNormPartialRope (M = 1, 2, 3, 4, 8, 12)."""
import ctypes
from pathlib import Path
import sys

import torch
import torch_npu
import custom_ops  # noqa: F401


def main():
    so = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/data/deploy/rope-aiv-gate-20261217/libfused_qnorm_rope_aiv_tp2.so')
    lib = ctypes.CDLL(str(so))
    argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
    ]
    lib.launch_fused_qnorm_partial_rope_aiv_h32.argtypes = argtypes

    torch.npu.set_device(0)
    torch.manual_seed(2026)
    dummy = torch.ones((512,), device='npu', dtype=torch.bfloat16)
    eps = 1e-6

    for bs in (1, 2, 3, 4, 8, 12):
        q0 = torch.randn(bs, 32, 512, device='npu', dtype=torch.bfloat16)
        kv0 = torch.randn(bs, 1, 512, device='npu', dtype=torch.bfloat16)
        angles = torch.randn(bs, 32, device='npu', dtype=torch.float32)
        cos = torch.cos(angles).repeat_interleave(2, dim=-1).to(torch.bfloat16).contiguous()
        sin = torch.sin(angles).repeat_interleave(2, dim=-1).to(torch.bfloat16).contiguous()
        cos4 = cos.view(bs, 1, 1, 64)
        sin4 = sin.view(bs, 1, 1, 64)

        # Pure PyTorch FP32 reference: RmsNorm + Interleaved Partial RoPE [448:512]
        qf = q0.float()
        rms = torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)
        qf = qf * rms
        c = cos.float().unsqueeze(1)  # [bs, 1, 64]
        s = sin.float().unsqueeze(1)
        def rope_interleave(x_tail):
            x_even = x_tail[..., 0::2]
            x_odd = x_tail[..., 1::2]
            c_e = c[..., 0::2]
            s_e = s[..., 0::2]
            out = torch.empty_like(x_tail)
            out[..., 0::2] = x_even * c_e - x_odd * s_e
            out[..., 1::2] = x_even * s_e + x_odd * c_e
            return out
        qf[..., 448:] = rope_interleave(qf[..., 448:])
        q_ref = qf.to(torch.bfloat16)
        kvf = kv0.float()
        kvf[..., 448:] = rope_interleave(kvf[..., 448:])
        kv_ref = kvf.to(torch.bfloat16)

        q_opt = q0.clone()
        kv_opt = kv0.clone()
        st = torch.npu.current_stream().npu_stream
        lib.launch_fused_qnorm_partial_rope_aiv_h32(
            st, q_opt.data_ptr(), kv_opt.data_ptr(), cos.data_ptr(), sin.data_ptr(), bs, 1, eps
        )
        torch.npu.synchronize()

        dq = (q_opt.float() - q_ref.float()).abs().max().item()
        dkv = (kv_opt.float() - kv_ref.float()).abs().max().item()
        exact_q = (q_opt == q_ref).float().mean().item() * 100.0
        exact_kv = (kv_opt == kv_ref).float().mean().item() * 100.0
        print(f'bs={bs:2d} H=32: dq_max={dq:.5f} ({exact_q:.1f}% exact) | dkv_max={dkv:.5f} ({exact_kv:.1f}% exact)', flush=True)
        assert dq <= 0.032 and dkv <= 0.016, f'Accuracy gate failed at bs={bs}: dq={dq}, dkv={dkv}'
    print('[H=32 ACCURACY GATE PASS]', flush=True)


if __name__ == '__main__':
    main()

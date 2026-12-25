"""Standalone NPU 2 gate comparing old libfused_qnorm_rope_aiv.so (MAX_M=8)
vs unified libfused_qnorm_rope_aiv_tp2.so (MAX_M=12) on TP1 H=64 for M in [1,2,4,8,9,10,11,12].
"""
import ctypes
import json
import sys
from pathlib import Path
import torch
import torch_npu


def ref_qnorm_rope_h64(q0, kv0, cos, sin, eps):
    qf = q0.float()
    rms = torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)
    qf = qf * rms
    c = cos.float().unsqueeze(1)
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
    return q_ref, kv_ref


def run_lib(so_path: Path, cases):
    lib = ctypes.CDLL(str(so_path))
    fn = lib.launch_fused_qnorm_partial_rope_aiv
    fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
    ]
    fn.restype = None
    out = {}
    for bs, (q0, kv0, cos, sin, q_ref, kv_ref, eps) in cases.items():
        q_opt = q0.clone()
        kv_opt = kv0.clone()
        st = torch.npu.current_stream().npu_stream
        fn(st, q_opt.data_ptr(), kv_opt.data_ptr(), cos.data_ptr(), sin.data_ptr(), bs, 1, eps)
        torch.npu.synchronize()
        dq = (q_opt.float() - q_ref.float()).abs().max().item()
        dkv = (kv_opt.float() - kv_ref.float()).abs().max().item()
        exact_q = (q_opt == q_ref).float().mean().item() * 100.0
        exact_kv = (kv_opt == kv_ref).float().mean().item() * 100.0
        noop_q = bool(torch.equal(q_opt, q0))
        noop_kv = bool(torch.equal(kv_opt, kv0))
        out[str(bs)] = dict(
            dq_max=round(dq, 6),
            dkv_max=round(dkv, 6),
            exact_q_pct=round(exact_q, 2),
            exact_kv_pct=round(exact_kv, 2),
            noop_q=noop_q,
            noop_kv=noop_kv,
            pass_tol=(dq <= 0.032 and dkv <= 0.016),
        )
        print(
            f"[{so_path.name}] M={bs:2d} H=64: dq_max={dq:.5f} ({exact_q:5.1f}% exact) "
            f"| dkv_max={dkv:.5f} ({exact_kv:5.1f}% exact) | noop=({noop_q},{noop_kv})",
            flush=True,
        )
    return out


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/experiment/logs/gate_rope_h64.json")
    torch.npu.set_device(0)
    torch.manual_seed(2026)
    eps = 1e-6
    cases = {}
    for bs in (1, 2, 4, 8, 9, 10, 11, 12):
        q0 = torch.randn(bs, 64, 512, device="npu", dtype=torch.bfloat16)
        kv0 = torch.randn(bs, 1, 512, device="npu", dtype=torch.bfloat16)
        angles = torch.randn(bs, 32, device="npu", dtype=torch.float32)
        cos = torch.cos(angles).repeat_interleave(2, dim=-1).to(torch.bfloat16).contiguous()
        sin = torch.sin(angles).repeat_interleave(2, dim=-1).to(torch.bfloat16).contiguous()
        q_ref, kv_ref = ref_qnorm_rope_h64(q0, kv0, cos, sin, eps)
        cases[bs] = (q0, kv0, cos, sin, q_ref, kv_ref, eps)

    old_so = Path("/opt/cut2/libfused_qnorm_rope_aiv.so")
    tp2_so = Path("/opt/cut2/libfused_qnorm_rope_aiv_tp2.so")
    res = {
        "old_so": run_lib(old_so, cases),
        "tp2_so": run_lib(tp2_so, cases),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    # Verify expected contract: tp2_so passes ALL M=1..12 on H=64
    for m in (1, 2, 4, 8, 9, 10, 11, 12):
        assert res["tp2_so"][str(m)]["pass_tol"], f"tp2_so failed at M={m}: {res['tp2_so'][str(m)]}"
    print("[ROPE H=64 GATE DONE]", flush=True)


if __name__ == "__main__":
    main()

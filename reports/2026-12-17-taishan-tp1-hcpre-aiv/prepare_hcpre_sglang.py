"""Patch SGLang mhc.py::npu_hc_pre to dispatch decode M<=8 to kt_hcpre_aiv when KT_HCPRE_AIV=1."""
import hashlib
from pathlib import Path
import sys


def once(txt: str, old: str, new: str) -> str:
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f'Anchor count={cnt}:\n{old[:200]}')
    return txt.replace(old, new, 1)


def main():
    root = Path(sys.argv[1])
    p = root / 'python/sglang/kernels/ops/layernorm/mhc.py'
    txt = p.read_text(encoding='utf-8')
    if 'try_hc_pre_aiv' not in txt:
        old = (
            '    y, post, comb = torch.ops.custom.npu_hc_pre(\n'
            '        x,\n'
            '        hc_fn,\n'
            '        hc_scale,\n'
            '        hc_base,\n'
            '        hc_mult=hc_mult,\n'
            '        hc_sinkhorn_iters=hc_sinkhorn_iters,\n'
            '        norm_eps=rms_norm_eps,\n'
            '        hc_eps=hc_eps,\n'
            '    )\n'
        )
        new = (
            '    from kt_hcpre_aiv import try_hc_pre_aiv as _kt_try_hc_pre_aiv\n'
            '    _kt_aiv_res = _kt_try_hc_pre_aiv(\n'
            '        x, hc_fn, hc_scale, hc_base,\n'
            '        hc_mult=hc_mult,\n'
            '        hc_sinkhorn_iters=hc_sinkhorn_iters,\n'
            '        rms_norm_eps=rms_norm_eps,\n'
            '        hc_eps=hc_eps,\n'
            '    )\n'
            '    if _kt_aiv_res is not None:\n'
            '        return _kt_aiv_res\n'
            + old
        )
        txt = once(txt, old, new)
        compile(txt, str(p), 'exec')
        p.write_text(txt, encoding='utf-8', newline='\n')
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    print(f'[HCPRE PATCH OK] mhc.py sha256={sha}', flush=True)


if __name__ == '__main__':
    main()

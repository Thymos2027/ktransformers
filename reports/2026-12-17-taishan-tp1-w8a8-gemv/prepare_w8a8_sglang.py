"""Patch SGLang NPUW8A8Int8DynamicLinearMethod.apply for Cut #3 (KT_W8A8_NZ_GEMV=1)."""
import hashlib
from pathlib import Path
import sys


def once(txt: str, old: str, new: str) -> str:
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f'Anchor count={cnt}:\n{old[:240]}')
    return txt.replace(old, new, 1)


def main():
    root = Path(sys.argv[1])
    p = root / 'python/sglang/srt/hardware_backend/npu/quantization/linear_method_npu.py'
    txt = p.read_text(encoding='utf-8')
    if 'try_w8a8_nz_gemv' not in txt:
        old = (
            '    def apply(\n'
            '        self,\n'
            '        layer: torch.nn.Module,\n'
            '        x: torch.Tensor,\n'
            '        bias: Optional[torch.Tensor] = None,\n'
            '    ) -> torch.Tensor:\n\n'
            '        if isinstance(x, tuple):\n'
        )
        new = (
            '    def apply(\n'
            '        self,\n'
            '        layer: torch.nn.Module,\n'
            '        x: torch.Tensor,\n'
            '        bias: Optional[torch.Tensor] = None,\n'
            '    ) -> torch.Tensor:\n\n'
            '        from kt_w8a8_gemv import try_w8a8_nz_gemv as _kt_w8a8\n'
            '        _kt_out = _kt_w8a8(x, layer.weight, layer.weight_scale, bias)\n'
            '        if _kt_out is not None:\n'
            '            return _kt_out\n\n'
            '        if isinstance(x, tuple):\n'
        )
        txt = once(txt, old, new)
        compile(txt, str(p), 'exec')
        p.write_text(txt, encoding='utf-8', newline='\n')
    print(f'[W8A8 PATCH OK] linear_method_npu.py sha256={hashlib.sha256(p.read_bytes()).hexdigest()}', flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Env-gated SGLang patcher for Cut #4A (BF16 20-AIC Cube qkv_a) and Cut #4B (Fused Mask Routing AIV).

Zero overhead when KT_BF16_QKV_CUBE=0 and KT_FUSED_MASK_ROUTE_AIV=0 (defaults).
"""
import hashlib
from pathlib import Path
import sys


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def once(txt: str, old: str, new: str) -> str:
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f"Expected 1 match, got {cnt}:\n{old[:240]}")
    return txt.replace(old, new, 1)


def patch_mask_route(root: Path):
    p = root / "python/sglang/srt/layers/moe/kt_ep_wrapper.py"
    txt = p.read_text(encoding="utf-8")
    if "try_fused_mask_route_aiv" not in txt:
        old = (
            "    mask_on_device = gpu_experts_mask.to(topk_ids.device)\n"
            "    index_on_device = logical_to_gpu_index.to(topk_ids.device)\n"
        )
        new = (
            "    mask_on_device = gpu_experts_mask.to(topk_ids.device)\n"
            "    index_on_device = logical_to_gpu_index.to(topk_ids.device)\n"
            "    from kt_cut4 import try_fused_mask_route_aiv as _kt_fmr\n"
            "    _fmr_out = _kt_fmr(topk_ids, topk_weights, mask_on_device, index_on_device)\n"
            "    if _fmr_out is not None:\n"
            "        return _fmr_out\n"
        )
        txt = once(txt, old, new)
        compile(txt, str(p), "exec")
        p.write_text(txt, encoding="utf-8", newline="\n")
    print(f"[CUT4B PATCH OK] kt_ep_wrapper.py sha256={sha256_file(p)}", flush=True)


def patch_wqkv_a(root: Path):
    p = root / "python/sglang/srt/models/deepseek_v4.py"
    txt = p.read_text(encoding="utf-8")
    if "try_bf16_qkv_cube" not in txt:
        old = "        if self.fuse_wqa_wkv:\n            qkv_a, _ = self.wqkv_a(x_linear)\n"
        new = (
            "        if self.fuse_wqa_wkv:\n"
            "            from kt_cut4 import try_bf16_qkv_cube as _kt_bf16_cube\n"
            "            _qkv_opt = _kt_bf16_cube(self.wqkv_a, x_linear)\n"
            "            qkv_a = _qkv_opt if _qkv_opt is not None else self.wqkv_a(x_linear)[0]\n"
        )
        cnt = txt.count(old)
        if cnt < 1:
            raise RuntimeError(f"Expected >=1 match for wqkv_a, got {cnt}")
        txt = txt.replace(old, new)
        compile(txt, str(p), "exec")
        p.write_text(txt, encoding="utf-8", newline="\n")
        print(f"[CUT4A PATCH OK] patched {cnt} sites in deepseek_v4.py sha256={sha256_file(p)}", flush=True)
    else:
        print(f"[CUT4A PATCH OK] already patched deepseek_v4.py sha256={sha256_file(p)}", flush=True)


def main():
    root = Path(sys.argv[1]).resolve()
    patch_mask_route(root)
    patch_wqkv_a(root)


if __name__ == "__main__":
    main()

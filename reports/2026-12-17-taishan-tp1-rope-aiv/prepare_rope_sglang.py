"""Patch SGLang for Cut #2:
  - Cut #2A (KT_ROPE_STEP_CACHE=1): per-forward deduplication of Dsv4NpuRoPE.get_cos_sin
    (eliminating ~334/338 GatherV3 + ~230/235 Cast + ~42/43 Neg per step, 0-ULP bit-exact!).
  - Cut #2B (KT_FUSED_QNORM_ROPE_AIV=1): 33-core pure AIV FusedQNormPartialRope + 32-core PartialRope64H.
"""
import hashlib
from pathlib import Path
import sys


def once(txt: str, old: str, new: str) -> str:
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f'Anchor count={cnt}:\n{old[:240]}')
    return txt.replace(old, new, 1)


def patch_dsv4_rope(root: Path):
    p = root / 'python/sglang/srt/hardware_backend/npu/dsv4/dsv4_rope.py'
    txt = p.read_text(encoding='utf-8')
    if '_step_cache' not in txt:
        txt = once(
            txt,
            'import torch\n',
            'import os\nimport torch\n',
        )
        txt = once(
            txt,
            '    _instances: dict[int, "Dsv4NpuRoPE"] = {}\n',
            '    _instances: dict[int, "Dsv4NpuRoPE"] = {}\n'
            '    _step_cache: dict = {}\n'
            '    _step_cache_enabled: bool = os.environ.get("KT_ROPE_STEP_CACHE", "0") == "1"\n\n'
            '    @classmethod\n'
            '    def reset_step_cache(cls) -> None:\n'
            '        cls._step_cache.clear()\n',
        )
        old_get = (
            '        cache_dtype = dtype if cache_dtype is None else cache_dtype\n'
            '        cos_cache, sin_cache = self.ensure_tables(cache_dtype, allow_build=allow_build)\n'
            '        cos = cos_cache.index_select(0, positions)\n'
            '        sin = sin_cache.index_select(0, positions)\n'
            '        if inverse:\n'
            '            sin = -sin\n'
            '        if cos.dtype != dtype:\n'
            '            cos = cos.to(dtype)\n'
            '            sin = sin.to(dtype)\n'
            '        if view_4d:\n'
            '            rope_dim = cos.shape[-1]\n'
            '            cos = cos.view(-1, 1, 1, rope_dim)\n'
            '            sin = sin.view(-1, 1, 1, rope_dim)\n'
            '        return cos, sin\n'
        )
        new_get = (
            '        cache_dtype = dtype if cache_dtype is None else cache_dtype\n'
            '        if self._step_cache_enabled:\n'
            '            _key = (id(self), id(positions), dtype, cache_dtype, inverse, view_4d)\n'
            '            _hit = self._step_cache.get(_key)\n'
            '            if _hit is not None:\n'
            '                return _hit[1], _hit[2]\n'
            '            if inverse:\n'
            '                _fwd_hit = self._step_cache.get((id(self), id(positions), dtype, cache_dtype, False, view_4d))\n'
            '                if _fwd_hit is not None:\n'
            '                    _res = (positions, _fwd_hit[1], -_fwd_hit[2])\n'
            '                    self._step_cache[_key] = _res\n'
            '                    return _res[1], _res[2]\n'
            '        cos_cache, sin_cache = self.ensure_tables(cache_dtype, allow_build=allow_build)\n'
            '        cos = cos_cache.index_select(0, positions)\n'
            '        sin = sin_cache.index_select(0, positions)\n'
            '        if inverse:\n'
            '            sin = -sin\n'
            '        if cos.dtype != dtype:\n'
            '            cos = cos.to(dtype)\n'
            '            sin = sin.to(dtype)\n'
            '        if view_4d:\n'
            '            rope_dim = cos.shape[-1]\n'
            '            cos = cos.view(-1, 1, 1, rope_dim)\n'
            '            sin = sin.view(-1, 1, 1, rope_dim)\n'
            '        if self._step_cache_enabled:\n'
            '            self._step_cache[_key] = (positions, cos, sin)\n'
            '        return cos, sin\n'
        )
        txt = once(txt, old_get, new_get)
        compile(txt, str(p), 'exec')
        p.write_text(txt, encoding='utf-8', newline='\n')
    print(f'[ROPE PATCH OK] dsv4_rope.py sha256={hashlib.sha256(p.read_bytes()).hexdigest()}', flush=True)


def patch_deepseek_v4(root: Path):
    p = root / 'python/sglang/srt/models/deepseek_v4.py'
    txt = p.read_text(encoding='utf-8')
    if 'Dsv4NpuRoPE.reset_step_cache()' not in txt:
        txt = once(
            txt,
            '        # Reset Compressor\'s per-step freqs_cis cache from any previous step.\n',
            '        Dsv4NpuRoPE.reset_step_cache()\n'
            '        # Reset Compressor\'s per-step freqs_cis cache from any previous step.\n',
        )
    if 'try_fused_qnorm_partial_rope_aiv' not in txt:
        old_qkv = (
            '            q = torch_npu.npu_rms_norm(q, _dummy, self.eps)[0]\n\n'
            '            if qkv_a is not None:\n'
            '                kv = qkv_a[..., self.q_lora_rank :]\n'
            '            else:\n'
            '                kv, _ = self.wkv(x)\n'
            '            kv = self.kv_norm(kv)\n\n'
            '            cos4, sin4 = self._get_npu_rope_position_cache(\n'
            '                positions, q.dtype, inverse=False\n'
            '            )\n'
            '            Dsv4NpuRoPE.apply_rotary_mul_inplace(\n'
            '                q,\n'
            '                kv.unsqueeze(1),\n'
            '                cos4,\n'
            '                sin4,\n'
            '                qk_nope_dim=self.qk_nope_head_dim,\n'
            '            )\n'
        )
        new_qkv = (
            '            if qkv_a is not None:\n'
            '                kv = qkv_a[..., self.q_lora_rank :]\n'
            '            else:\n'
            '                kv, _ = self.wkv(x)\n'
            '            kv = self.kv_norm(kv)\n\n'
            '            cos4, sin4 = self._get_npu_rope_position_cache(\n'
            '                positions, q.dtype, inverse=False\n'
            '            )\n'
            '            from kt_rope_aiv import try_fused_qnorm_partial_rope_aiv as _kt_fqnr\n'
            '            if not _kt_fqnr(q, kv, cos4, sin4, self.eps, self.qk_nope_head_dim):\n'
            '                q = torch_npu.npu_rms_norm(q, _dummy, self.eps)[0]\n'
            '                Dsv4NpuRoPE.apply_rotary_mul_inplace(\n'
            '                    q,\n'
            '                    kv.unsqueeze(1),\n'
            '                    cos4,\n'
            '                    sin4,\n'
            '                    qk_nope_dim=self.qk_nope_head_dim,\n'
            '                )\n'
        )
        txt = once(txt, old_qkv, new_qkv)

        old_o = (
            '            Dsv4NpuRoPE.apply_rotary_mul_inplace(\n'
            '                o,\n'
            '                None,\n'
            '                cos4,\n'
            '                sin4,\n'
            '                qk_nope_dim=self.qk_nope_head_dim,\n'
            '            )\n'
        )
        new_o = (
            '            from kt_rope_aiv import try_partial_rope_64h_aiv as _kt_pr64\n'
            '            if not _kt_pr64(o, cos4, sin4, self.qk_nope_head_dim):\n'
            '                Dsv4NpuRoPE.apply_rotary_mul_inplace(\n'
            '                    o,\n'
            '                    None,\n'
            '                    cos4,\n'
            '                    sin4,\n'
            '                    qk_nope_dim=self.qk_nope_head_dim,\n'
            '                )\n'
        )
        txt = once(txt, old_o, new_o)
        compile(txt, str(p), 'exec')
        p.write_text(txt, encoding='utf-8', newline='\n')
    print(f'[ROPE PATCH OK] deepseek_v4.py sha256={hashlib.sha256(p.read_bytes()).hexdigest()}', flush=True)


def main():
    root = Path(sys.argv[1])
    patch_dsv4_rope(root)
    patch_deepseek_v4(root)


if __name__ == '__main__':
    main()

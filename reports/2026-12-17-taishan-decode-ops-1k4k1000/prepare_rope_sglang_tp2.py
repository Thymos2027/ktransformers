"""Patch SGLang for Cut #2 (TP1 + TP2 + MTP2 safe):
  - Cut #2A (KT_ROPE_STEP_CACHE=1): per-forward deduplication of Dsv4NpuRoPE.get_cos_sin,
    reset at BOTH DeepseekV4ForCausalLM.forward() and DeepseekV4NextN.forward().
  - Cut #2B (KT_FUSED_QNORM_ROPE_AIV=1): 33-core pure AIV FusedQNormPartialRope (H=64 & H=32).
"""
import hashlib
from pathlib import Path
import sys

# Reuse Cut #2 patcher for dsv4_rope.py and deepseek_v4.py, and also add reset_step_cache() in deepseek_v4_nextn.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_rope_sglang as base_patcher


def patch_deepseek_v4_nextn(root: Path):
    p = root / 'python/sglang/srt/models/deepseek_v4_nextn.py'
    if not p.is_file():
        return
    txt = p.read_text(encoding='utf-8')
    if 'Dsv4NpuRoPE.reset_step_cache()' not in txt:
        anchor = '        hidden_states, pre_hc_head = self.model(input_ids, positions, forward_batch)\n'
        cnt = txt.count(anchor)
        if cnt != 1:
            raise RuntimeError(f'deepseek_v4_nextn anchor count={cnt}')
        replacement = (
            '        from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE\n'
            '        Dsv4NpuRoPE.reset_step_cache()\n'
            '        hidden_states, pre_hc_head = self.model(input_ids, positions, forward_batch)\n'
        )
        txt = txt.replace(anchor, replacement, 1)
        compile(txt, str(p), 'exec')
        p.write_text(txt, encoding='utf-8', newline='\n')
    print(f'[ROPE PATCH OK] deepseek_v4_nextn.py sha256={hashlib.sha256(p.read_bytes()).hexdigest()}', flush=True)


def main():
    root = Path(sys.argv[1])
    base_patcher.patch_dsv4_rope(root)
    base_patcher.patch_deepseek_v4(root)
    patch_deepseek_v4_nextn(root)


if __name__ == '__main__':
    main()

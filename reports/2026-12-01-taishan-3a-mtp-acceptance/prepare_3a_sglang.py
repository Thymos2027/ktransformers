"""Prepare isolated SGLang tree for 3A Formal MTP Acceptance on TaiShan.

Applies ONLY the 2 minimal MTP fixes on top of finalized TP2/K64/c96 SGLang
(zero profiling/timing hooks so formal numbers are 100% clean):
  1. kt_ep_wrapper.py: skip KT CPU offload inside draft_model_build_scope() so mtp.0 loads
     all 256 W8A8 experts onto NPU (~3.1 GiB/card on TP2) instead of colliding with layer 0 GGUF.
  2. deepseek_v4.py: add "mtp.0.head": "model.shared_head.head" and "mtp.0.": "model.decoder."
     to DeepseekV4ForCausalLM.hf_to_sglang_mapper so compressed-tensors ignore list matches
     mtp.0.attn.{wq_a,wkv,wo_a} and mtp.0.head.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def once(text: str, old: str, new: str) -> str:
    c = text.count(old)
    if c != 1:
        raise ValueError(f'Anchor count={c} (expected 1): {old[:120]!r}')
    return text.replace(old, new, 1)


def main():
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    manifest = Path(sys.argv[3])

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True)

    # 1. kt_ep_wrapper.py
    kt_p = dst / 'python/sglang/srt/layers/moe/kt_ep_wrapper.py'
    kt_txt = kt_p.read_text(encoding='utf-8')
    if 'in_speculative_scope' not in kt_txt:
        kt_txt = once(
            kt_txt,
            '    if server_args.kt_weight_path is None:\n        return None\n',
            '    if server_args.kt_weight_path is None:\n'
            '        return None\n'
            '    try:\n'
            '        from sglang.srt.runtime_context import get_flags\n'
            '        if getattr(get_flags().moe, "in_speculative_scope", False):\n'
            '            logger.warning(\n'
            '                "[KT MTP GUARD] Skipping KT CPU offload for speculative draft layer_idx=%s (keeping all experts on NPU)",\n'
            '                layer_idx,\n'
            '            )\n'
            '            return None\n'
            '    except Exception:\n'
            '        pass\n',
        )
        kt_p.write_text(kt_txt, encoding='utf-8')

    # 2. deepseek_v4.py
    dv4_p = dst / 'python/sglang/srt/models/deepseek_v4.py'
    dv4_txt = dv4_p.read_text(encoding='utf-8')
    if '"mtp.0.head": "model.shared_head.head"' not in dv4_txt:
        if '            "mtp.0.": "model.decoder.",\n' in dv4_txt:
            dv4_txt = once(
                dv4_txt,
                '            "mtp.0.": "model.decoder.",\n',
                '            "mtp.0.head": "model.shared_head.head",\n'
                '            "mtp.0.": "model.decoder.",\n',
            )
        else:
            dv4_txt = once(
                dv4_txt,
                '        orig_to_new_prefix={\n'
                '            "layers.": "model.layers.",\n'
                '            "head": "lm_head",\n'
                '        },\n',
                '        orig_to_new_prefix={\n'
                '            "layers.": "model.layers.",\n'
                '            "mtp.0.head": "model.shared_head.head",\n'
                '            "mtp.0.": "model.decoder.",\n'
                '            "head": "lm_head",\n'
                '        },\n',
            )
        dv4_p.write_text(dv4_txt, encoding='utf-8')

    res = {
        'kt_ep_wrapper.py': sha256_file(kt_p),
        'deepseek_v4.py': sha256_file(dv4_p),
    }
    manifest.write_text(json.dumps(dict(src=str(src), dst=str(dst), sha256=res), indent=2) + '\n', encoding='utf-8')
    print(f'[PATCH 3A-FORMAL OK] {json.dumps(res)}', flush=True)


if __name__ == '__main__':
    main()

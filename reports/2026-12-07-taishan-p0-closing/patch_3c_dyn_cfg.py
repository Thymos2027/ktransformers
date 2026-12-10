"""Patch isolated SGLang tree for P0-3: dynamic per-prefill resident overwrite toggle.

Reads KT_DYN_RESIDENT_CFG_PATH (JSON: {"allow_update": true|false}) at layer_idx == 0 of each
streaming prefill forward pass so both TP ranks take the identical decision across all 43 layers.
"""
import hashlib
import json
from pathlib import Path
import sys


def once(text: str, old: str, new: str) -> str:
    c = text.count(old)
    if c != 1:
        raise ValueError(f'Anchor count={c} (expected 1): {old[:120]!r}')
    return text.replace(old, new, 1)


def main():
    sglang_dir = Path(sys.argv[1])
    manifest = Path(sys.argv[2])
    p = sglang_dir / 'python/sglang/srt/layers/moe/kt_stream_prefill.py'
    txt = p.read_text(encoding='utf-8')

    if '_KT_DYN_RESIDENT_CFG_PATH' not in txt:
        txt = once(
            txt,
            '_KT_DYN_RESIDENT = os.environ.get("KT_DYNAMIC_RESIDENT", "") == "1"\n',
            '_KT_DYN_RESIDENT = os.environ.get("KT_DYNAMIC_RESIDENT", "") == "1"\n'
            '_KT_DYN_RESIDENT_CFG_PATH = os.environ.get("KT_DYN_RESIDENT_CFG_PATH", "")\n'
            '_KT_DYN_ALLOW_THIS_PREFILL = _KT_DYN_RESIDENT\n'
            'def _kt_resolve_dyn_allow(layer_idx: int, tp_rank: int, num_tokens: int) -> bool:\n'
            '    global _KT_DYN_ALLOW_THIS_PREFILL\n'
            '    if layer_idx == 0:\n'
            '        allow = _KT_DYN_RESIDENT\n'
            '        if _KT_DYN_RESIDENT_CFG_PATH:\n'
            '            try:\n'
            '                import json as _j\n'
            '                with open(_KT_DYN_RESIDENT_CFG_PATH, "r", encoding="utf-8") as _f:\n'
            '                    allow = bool(_j.load(_f).get("allow_update", allow))\n'
            '            except Exception:\n'
            '                pass\n'
            '        _KT_DYN_ALLOW_THIS_PREFILL = allow\n'
            '        logger.info(\n'
            '            "[KT_STREAM] dyn_resident_gate rank=%d layer=0 tokens=%d allow_update=%s",\n'
            '            tp_rank, num_tokens, allow,\n'
            '        )\n'
            '    return _KT_DYN_ALLOW_THIS_PREFILL\n',
        )

        txt = once(
            txt,
            '    # Dynamic resident: fail-fast when tp_size > 1 to prevent cross-rank slot/mask divergence.\n'
            '    if _KT_DYN_RESIDENT:\n',
            '    # Dynamic resident: fail-fast when tp_size > 1 to prevent cross-rank slot/mask divergence.\n'
            '    if _kt_resolve_dyn_allow(layer_idx, tp_rank, int(x.shape[0])):\n',
        )
        p.write_text(txt, encoding='utf-8')

    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(dict(file=str(p), sha256=sha), indent=2) + '\n', encoding='utf-8')
    print(f'[PATCH P0-3C OK] sha256={sha}', flush=True)


if __name__ == '__main__':
    main()

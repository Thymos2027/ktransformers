"""Minimal patch on isolated full-stack SGLang tree for Socket-isolated DP2 dual-replica:
  - Wire KT_NUMA_NODES env var (e.g. '0,1' or '2,3') into KTMoEWrapper(numa_nodes=...)
    so WorkerPool pins subpools strictly to the assigned physical NUMA nodes.
  - Copy kt_prefill_opt.py, mxfp4_fused_fast.cpp, kt_host_copy.cpp.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys

BASE = 'python/sglang/srt/layers/moe/'
WRAPPER = BASE + 'kt_ep_wrapper.py'
EXPECTED_SHA = '04a54a8aff6db034cb41f402ef4f27cb95f32cb2c80b2cf3a1536421b195e1b3'


def once(text: str, old: str, new: str) -> str:
    n = text.count(old)
    if n != 1:
        raise ValueError(f'Anchor count={n} (expected 1): {old[:120]!r}')
    return text.replace(old, new, 1)


def patch_ep_wrapper(text: str) -> str:
    text = once(
        text,
        '                threadpool_count=self.kt_config.threadpool_count,\n'
        '                numa_nodes=None,\n',
        '                threadpool_count=self.kt_config.threadpool_count,\n'
        '                numa_nodes=(\n'
        '                    [int(x) for x in os.environ["KT_NUMA_NODES"].split(",") if x.strip()]\n'
        '                    if os.environ.get("KT_NUMA_NODES", "").strip()\n'
        '                    else None\n'
        '                ),\n',
    )
    return text


def main(sglang_root: Path, patch_dir: Path):
    wpath = sglang_root / WRAPPER
    raw = wpath.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != EXPECTED_SHA:
        raise ValueError(f'Base SHA mismatch for {WRAPPER}: got {actual}, expected {EXPECTED_SHA}')
    new_text = patch_ep_wrapper(raw.decode('utf-8'))
    compile(new_text, WRAPPER, 'exec')
    wpath.write_text(new_text, encoding='utf-8', newline='\n')
    after = {WRAPPER: hashlib.sha256(wpath.read_bytes()).hexdigest()}

    for fname in ('kt_prefill_opt.py', 'mxfp4_fused_fast.cpp', 'kt_host_copy.cpp'):
        src = patch_dir / fname
        dst = sglang_root / BASE / fname
        shutil.copyfile(src, dst)
        if fname.endswith('.py'):
            compile(dst.read_text(encoding='utf-8'), fname, 'exec')
        after[BASE + fname] = hashlib.sha256(dst.read_bytes()).hexdigest()

    out = dict(before={WRAPPER: EXPECTED_SHA}, after=after, feature='Socket-isolated DP2 dual-replica KT_NUMA_NODES support')
    (sglang_root.parent / 'dp2-patch-manifest.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())

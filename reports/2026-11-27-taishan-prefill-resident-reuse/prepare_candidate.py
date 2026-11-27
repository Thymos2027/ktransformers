"""Keep the previous fixed arm intact and add in-prefill target selection."""
import hashlib
import json
from pathlib import Path
import sys

from ablation_prepare import IDENTITIES, BASE, once, patched


def main(root):
    after = {}
    for name,expected in IDENTITIES.items():
        path = root/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Pinned source changed: '+name)
        text = patched(name,path.read_text())
        if name.endswith('kt_stream_prefill.py'):
            text = once(text, '\n    top = _pick_resident_top(counts, K)\n',
                '\n    from .kt_ablation import select_resident_top\n'
                '    top = select_resident_top(L, counts, K)\n')
        compile(text,name,'exec')
        path.write_text(text,encoding='utf-8',newline='\n')
        after[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ('kt_ablation.py','ablation_base.py','base_residency.py','residency_policy.py'):
        path = root/BASE/'layers/moe'/name
        if path.exists():
            raise ValueError('Module already exists: '+name)
        text = (Path(__file__).parent/name).read_text()
        if name == 'ablation_base.py':
            text = once(text, "        directory = ROOT / 'audits'",
                        "        result.update(self.extra_audit())\n        directory = ROOT / 'audits'")
        compile(text,name,'exec')
        path.write_text(text,encoding='utf-8',newline='\n')
        after[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root.parent/'candidate.json').write_text(json.dumps(dict(before=IDENTITIES,after=after,
        feature='Same fixed experts: end-prefill prepared H2D versus direct streaming-pool gather',
        reference_commit='05e0d00',new_native_extension=False),indent=2)+'\n')


if __name__ == '__main__':main(Path(sys.argv[1]))

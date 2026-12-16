"""Extend the frozen Step 0 patch in an isolated source archive."""
from pathlib import Path
import json
import hashlib
import sys
import step0_patch as old


IDENTITIES = old.IDENTITIES

def main(root):
    old.main(root)
    meta = root.parent / 'candidate.json'
    manifest = json.loads(meta.read_text())
    for rel in ('model_executor/model_runner.py', 'layers/moe/kt_stream_prefill.py'):
        path = root / old.BASE / rel
        src = path.read_text(encoding='utf8')
        if 'model_runner' in rel:
            needle = '    def forward(\n        self,\n        forward_batch: ForwardBatch,'
            src = old.once(src, needle, '    @trace_forward\n' + needle)
            src = old.once(src, '    @trace_forward\n', '    from trace_window import trace_forward\n    @trace_forward\n')
        else:
            start = '    blk13 = _MX_PP["w13"][par].to(dev, non_blocking=True)'
            end = '        return _mxfp4_convert_blk_fn()(blk13, blk2, H, I, out_w13=slot13, out_w2=slot2)'
            src = old.once(src, start, '    from trace_window import mark\n    mark(layer_idx, 0)\n' + start)
            src = old.once(src, end, '        mark(layer_idx, 1)\n' +
                           end.replace('return ', 'result = ') +
                           '\n        mark(layer_idx, 2)\n        return result')
        compile(src, str(path), 'exec')
        path.write_text(src, encoding='utf8', newline='\n')
        manifest['after'][old.BASE + rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest['feature'] = 'TP1 Step 0 staged timing and prefill-only timeline'
    meta.write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))

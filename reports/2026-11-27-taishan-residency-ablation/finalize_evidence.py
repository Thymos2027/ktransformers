from pathlib import Path
import hashlib,json

def finalize(core, final_phase, error, clean):
    candidate = json.loads((core.ROOT/'candidate.json').read_text()) if (core.ROOT/'candidate.json').exists() else {}
    actual_source = {}
    for name in candidate.get('after', {}):
        path = core.ROOT/'sglang'/name
        actual_source[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    core.atomic(core.ROOT/'deployed-source-sha256.json', actual_source)
    immutable = {}
    for path in core.ROOT.rglob('*'):
        relative = path.relative_to(core.ROOT)
        if (not path.is_file() or relative.parts[0] in ('sglang','__pycache__','mxfp4-kernel','kernel_meta')
                or path.suffix in ('.tmp','.tar','.gz','.so','.pyc')
                or path.name in ('heartbeat','status.json','thermal.jsonl','commands.jsonl','artifact-manifest.json')
                or path.name.startswith('controller.')):
            continue
        immutable[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    core.atomic(core.ROOT/'artifact-manifest.json', immutable)
    core.status(final_phase, error=error, cleanup_verified=clean, original_final_state='stopped',
                results_require_review=True, correctness_accepted=False)
    return int(bool(error))

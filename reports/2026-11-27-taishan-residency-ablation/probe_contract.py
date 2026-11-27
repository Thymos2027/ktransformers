"""Separate an interrupted probe from an actual ABI/conversion test failure."""
import json
from pathlib import Path

EXTENSION_SHA = '9b21e209ff3cfd63fe1068b18516b686962f69b7f4f8342a4bcef366931ef8c8'


def validate_probe(exit_code, log, root, interrupted=False):
    if exit_code != '0':
        reason = 'Probe interrupted by telemetry/abort' if interrupted else 'Probe process failed'
        raise RuntimeError(f'{reason}; container exit={exit_code}; see logs/environment.log')
    identities = [json.loads(line.split('KT environment: ',1)[1]) for line in log.splitlines()
                  if line.startswith('KT environment: ')]
    if len(identities) != 1 or identities[0].get('extension_sha256') != EXTENSION_SHA:
        raise RuntimeError('KT extension identity check failed')
    for name in ('kernel-probe.json','residency-hardware-gate.json'):
        path = Path(root)/name
        if not path.is_file():
            raise RuntimeError('Probe exited without its result: '+name)
        if not json.loads(path.read_text()).get('passed'):
            raise RuntimeError('Probe validation failed: '+name)
    return dict(passed=True, extension_sha256=EXTENSION_SHA)

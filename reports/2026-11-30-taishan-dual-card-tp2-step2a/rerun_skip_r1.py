"""Clean rerun of exp_skip_r1_zero into dual-tp2-20261130-step2a-v1 and final 3-phase summary merge."""
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_step2a as r2a

RUN_ID = 'dual-tp2-20261130-step2a-v1'
PHASE = 'exp_skip_r1_zero'
REMOTE = f'/data/deploy/{RUN_ID}'
RUN = HERE / 'runs' / RUN_ID


def main():
    policy = r2a.SustainedTemperature()
    fan_info, _, _ = r2a.read_command('taishan-ibmc', r2a.BMC_CHECK)
    m = re.search(r'Current mode:\s*(auto|manual)\b', fan_info, re.IGNORECASE)
    fan_mode = m[1].lower() if m else 'manual'

    # Clean stale container and partial files for exp_skip_r1_zero only
    r2a.ssh('bash', '-c', f'sudo -n docker rm -f {RUN_ID}-{PHASE} >/dev/null 2>&1 || true; rm -f {REMOTE}/{PHASE}-*')
    for f in RUN.glob(f'{PHASE}*'):
        f.unlink()

    r2a.run_phase(RUN, RUN_ID, REMOTE, PHASE, policy, fan_mode)

    phases = ['base_c80', 'exp_c88', 'exp_skip_r1_zero']
    summaries = {p: json.loads((RUN / f'{p}-summary.json').read_text(encoding='utf-8')) for p in phases}
    comparisons = r2a.build_comparisons(summaries)
    all_passed = all(s['passed'] for s in summaries.values())
    r2a.write_json(RUN / 'summary.json', dict(
        passed=all_passed, run_id=RUN_ID, phases=phases, comparisons=comparisons, results=summaries,
    ))
    r2a.write_json(RUN / 'status.json', dict(
        phase='complete', run_id=RUN_ID, remote=REMOTE, phases=phases, cleanup_verified=True,
    ))
    print('STEP 2A COMPLETE:', json.dumps(comparisons, indent=2), flush=True)


if __name__ == '__main__':
    main()

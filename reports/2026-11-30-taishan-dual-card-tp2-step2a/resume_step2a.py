"""Resume thermal monitoring & finalization for an already-running Step 2a phase after local server restart."""
import json
from pathlib import Path
import shlex
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_step2a as r2a


def main():
    run_id = sys.argv[1]
    phase = sys.argv[2]
    all_phases = sys.argv[3:]
    run = HERE / 'runs' / run_id
    remote = f'/data/deploy/{run_id}'
    name = f'{run_id}-{phase}'
    status = run / 'status.json'
    policy = r2a.SustainedTemperature()

    try:
        deadline = time.monotonic() + 2400
        while True:
            r2a.telemetry(run, policy)
            prog_raw = r2a.ssh('cat', f'{remote}/{phase}-progress.json', timeout=15) if r2a.ssh(
                'bash', '-c', f'test -f {shlex.quote(remote)}/{phase}-progress.json && echo Y || echo N'
            ) == 'Y' else ''
            if prog_raw:
                prog = json.loads(prog_raw)
                if prog.get('step') == 'complete':
                    break
            bench_alive = r2a.ssh('bash', '-c', f'pgrep -f "bench_client.py.*{phase}" >/dev/null && echo Y || echo N')
            if bench_alive != 'Y':
                # Double-check whether summary already exists
                has_sum = r2a.ssh('bash', '-c', f'test -f {shlex.quote(remote)}/{phase}-summary.json && echo Y || echo N')
                if has_sum == 'Y':
                    break
                raise RuntimeError(f'Remote bench_client for {phase} exited without producing summary')
            if not r2a.container_state(name)['Running']:
                raise RuntimeError(f'Server container {name} exited unexpectedly during {phase}')
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Resumed phase {phase} exceeded 2400s budget')
            time.sleep(3)
    finally:
        r2a.stop_server_container(name, run, phase)
        r2a.pull_phase_artifacts(run, remote, phase)

    for _ in range(15):
        s = r2a.telemetry(run, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            break
        time.sleep(2)
    r2a.assert_idle(r2a.telemetry(run, policy))

    summaries = {}
    for p in all_phases:
        summaries[p] = json.loads((run / f'{p}-summary.json').read_text(encoding='utf-8'))
    comparisons = r2a.build_comparisons(summaries)
    all_passed = all(s['passed'] for s in summaries.values())
    r2a.write_json(run / 'summary.json', dict(
        passed=all_passed,
        run_id=run_id,
        phases=all_phases,
        comparisons=comparisons,
        results=summaries,
    ))
    r2a.write_json(status, dict(phase='complete', run_id=run_id, remote=remote, phases=all_phases, cleanup_verified=True))
    print('RESUMED & COMPLETED:', run_id, flush=True)


if __name__ == '__main__':
    main()

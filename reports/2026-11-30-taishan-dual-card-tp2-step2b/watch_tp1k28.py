"""Attach read-only thermal guard to already-running tp1k28_32k phase (without spawning a duplicate client),
then stop container, collect artifacts, assert NPU idle, and merge final Step 2b summary.json."""
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_step2b as r2b

RUN_ID = 'dual-tp2-20261130-step2b-v1'
PHASE = 'tp1k28_32k'
REMOTE = f'/data/deploy/{RUN_ID}'
NAME = f'{RUN_ID}-{PHASE}'
RUN = HERE / 'runs' / RUN_ID
REMOTE_PID = '1142608'


def pid_alive(pid: str) -> bool:
    try:
        out = r2b.ssh('bash', '-c', f'kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD', timeout=15)
        return out.strip() == 'ALIVE'
    except Exception:
        return True


def main():
    policy = r2b.SustainedTemperature()
    deadline = time.monotonic() + 2400
    failed_err = None
    try:
        while True:
            r2b.telemetry(RUN, policy)
            if not pid_alive(REMOTE_PID):
                break
            if not r2b.container_state(NAME)['Running']:
                failed_err = f'Server container {NAME} exited unexpectedly'
                break
            if time.monotonic() >= deadline:
                failed_err = 'Timed out waiting for tp1k28_32k'
                break
            time.sleep(3)
    finally:
        r2b.stop_server_container(NAME, RUN, PHASE)
        r2b.pull_phase_artifacts(RUN, REMOTE, PHASE)

    for _ in range(15):
        s = r2b.telemetry(RUN, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            break
        time.sleep(2)
    r2b.assert_idle(r2b.telemetry(RUN, policy))

    if failed_err:
        raise RuntimeError(failed_err)

    prog = json.loads((RUN / f'{PHASE}-progress.json').read_text(encoding='utf-8'))
    if prog.get('step') != 'complete':
        raise RuntimeError(f'{PHASE} did not finish cleanly: {prog}')

    phases = ['tp2k64_32k', 'tp1k28_32k']
    summaries = {p: json.loads((RUN / f'{p}-summary.json').read_text(encoding='utf-8')) for p in phases}
    comparison = r2b.compare_tp2_vs_tp1(summaries)
    all_passed = all(s['passed'] for s in summaries.values())
    r2b.write_json(RUN / 'summary.json', dict(
        passed=all_passed, run_id=RUN_ID, phases=phases, comparison=comparison, results=summaries,
    ))
    r2b.write_json(RUN / 'status.json', dict(
        phase='complete', run_id=RUN_ID, remote=REMOTE, phases=phases, cleanup_verified=True,
    ))
    print('STEP 2B COMPLETE:', json.dumps(comparison, indent=2), flush=True)


if __name__ == '__main__':
    main()

"""Run a clean exp_skip_r1_zero container in the existing Step 2a workspace and merge final summary.json."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_step2a as r2a

RUN_ID = 'dual-tp2-20261130-step2a-v1'
PHASE = 'exp_skip_r1_zero'
REMOTE = f'/data/deploy/{RUN_ID}'
NAME = f'{RUN_ID}-{PHASE}-clean'
RUN = HERE / 'runs' / RUN_ID


def main():
    policy = r2a.SustainedTemperature()
    # Clean any leftover phase files from the interrupted attempt
    r2a.ssh('bash', '-c', f'rm -f {REMOTE}/{PHASE}-*', timeout=15)
    for p in RUN.glob(f'{PHASE}-*'):
        try:
            p.unlink(missing_ok=True)
        except PermissionError:
            pass
    for p in RUN.glob(f'{PHASE}.container.*'):
        try:
            p.unlink(missing_ok=True)
        except PermissionError:
            pass

    r2a.assert_idle(r2a.telemetry(RUN, policy))
    container_id = r2a.start_server_container(NAME, PHASE, REMOTE)
    r2a.write_json(RUN / 'status.json', dict(
        phase=PHASE, state='running', run_id=RUN_ID, remote=REMOTE,
        container=NAME, container_id=container_id,
    ))
    bench_proc = None
    try:
        bench_cmd = [
            'ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'taishan',
            shlex.join(['python3', '-u', f'{REMOTE}/bench_client.py', REMOTE, NAME, PHASE, '80', '1']),
        ]
        bench_log = (RUN / f'{PHASE}-clean-bench.log').open('w', encoding='utf-8')
        bench_proc = subprocess.Popen(
            bench_cmd, stdout=bench_log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        deadline = time.monotonic() + 1800
        while True:
            r2a.telemetry(RUN, policy)
            rc = bench_proc.poll()
            if rc is not None:
                bench_log.close()
                if rc != 0:
                    raise RuntimeError(f'bench_client failed for {PHASE} (exit={rc})')
                break
            if not r2a.container_state(NAME)['Running']:
                bench_proc.terminate()
                bench_log.close()
                raise RuntimeError(f'Server container {NAME} exited unexpectedly')
            if time.monotonic() >= deadline:
                bench_proc.terminate()
                bench_log.close()
                raise RuntimeError('Timed out')
            time.sleep(3)
    finally:
        if bench_proc is not None and bench_proc.poll() is None:
            bench_proc.terminate()
        r2a.stop_server_container(NAME, RUN, PHASE)
        r2a.pull_phase_artifacts(RUN, REMOTE, PHASE)

    for _ in range(15):
        s = r2a.telemetry(RUN, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            break
        time.sleep(2)
    r2a.assert_idle(r2a.telemetry(RUN, policy))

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
    print('CLEAN STEP 2A COMPLETE:', json.dumps(comparisons, indent=2), flush=True)


if __name__ == '__main__':
    main()

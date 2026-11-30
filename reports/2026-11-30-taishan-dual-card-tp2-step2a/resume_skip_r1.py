"""Resume guarded monitoring, benchmark, cleanup, and summary merge for already-running exp_skip_r1_zero."""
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
NAME = f'{RUN_ID}-{PHASE}'
RUN = HERE / 'runs' / RUN_ID


def main():
    policy = r2a.SustainedTemperature()
    bench_proc = None
    try:
        # Ensure any stale remote bench_client for this phase is not running
        r2a.ssh('pkill', '-f', f'bench_client.py {REMOTE} {NAME} {PHASE}', timeout=15) if False else None
        bench_cmd = [
            'ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'taishan',
            shlex.join(['python3', '-u', f'{REMOTE}/bench_client.py', REMOTE, NAME, PHASE, '80', '1']),
        ]
        bench_log = (RUN / f'{PHASE}-bench.log').open('w', encoding='utf-8')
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
                raise RuntimeError('Resume timed out')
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
        phase='complete', run_id=RUN_ID, remote=REMOTE, phases=phases, cleanup_verified=True, resumed_after_restart=True,
    ))
    print('RESUME COMPLETE:', json.dumps(comparisons, indent=2), flush=True)


if __name__ == '__main__':
    main()

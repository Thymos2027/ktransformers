"""Thermally-guarded orchestrator for Single-Card (TP1) Decode NPUGraph Pie Chart & Exact Shape Capture."""
import datetime as dt
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-11-27-taishan-residency-ablation'))
from telemetry_policy import direct_sample
from thermal_policy import SustainedTemperature

UNIFIED_REF = '/data/deploy/unified-v1-20261210'
KT_SB_PY = '/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'


def now_run_id():
    tz = dt.timezone(dt.timedelta(hours=8))
    return 'tp1-decode-pie-' + dt.datetime.now(tz).strftime('%Y%m%d-%H%M%S')


def command(args, timeout=90):
    result = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed ({result.returncode}): {result.stderr.strip()}')
    return result.stdout.strip()


def ssh(*args, timeout=90):
    return command(['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                    'taishan', shlex.join(args)], timeout)


def docker(*args, timeout=90):
    return ssh('sudo', '-n', 'docker', *args, timeout=timeout)


def write_json(path: Path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def container_state(name: str):
    return json.loads(docker('inspect', '--format', '{{json .State}}', name))


def telemetry(run: Path, policy: SustainedTemperature):
    sample = direct_sample()
    alarm = policy.check(sample['cards'], sample['sampled_at'])
    if len(sample['fans']) != 4 or min(sample['fans'].values()) < 4500:
        alarm = f'Fan telemetry missing or below 4500 RPM: {sample["fans"]}'
    if sample['acquisition_seconds'] > 10:
        alarm = 'Fan/NPU telemetry took more than 10 seconds to acquire'
    with (run / 'thermal.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(sample) + '\n')
    if alarm:
        raise RuntimeError(alarm)
    return sample


def wait_idle_npu2(run: Path, policy: SustainedTemperature):
    for _ in range(25):
        s = telemetry(run, policy)
        if 'No running processes found in NPU 2' in s['npu_raw']:
            return s
        time.sleep(2)
    s = telemetry(run, policy)
    if 'No running processes found in NPU 2' not in s['npu_raw']:
        raise RuntimeError('TaiShan NPU 2 must be idle')
    return s


def start_container(name: str, remote: str):
    args = [
        'run', '-d', '--init', '--name', name, '--restart', 'no', '--network', 'host',
        '--ipc', 'host', '--privileged', '--security-opt', 'seccomp=unconfined',
        '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864',
        '--volumes-from', ORIGINAL + ':ro',
        '-v', remote + ':/experiment:rw',
        '-v', KT_SB_PY + ':/opt/pypkg/kt_kernel:ro',
        '-w', '/experiment',
    ]
    # Single-card NPU 2 only (NPU 5 untouched!)
    for d in ('davinci2', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_tp1_prof.sh')


def stop_container(name: str, run: Path):
    listing = docker('ps', '-a', '--filter', f'name=^{name}$', '--format', '{{.Names}}')
    if listing != name:
        return
    state = container_state(name)
    if state['Running']:
        docker('stop', '--time', '45', name, timeout=80)
    for _ in range(15):
        state = container_state(name)
        if not state['Running']:
            break
        time.sleep(2)
    logs = subprocess.run(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan',
         shlex.join(['sudo', '-n', 'docker', 'logs', name])],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60,
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    (run / 'container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / 'container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def scp_back(remote: str, relpath: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ['scp', '-q', f'taishan:{remote}/{relpath}', str(dst)],
        capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else now_run_id()
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    remote = f'/data/deploy/{run_id}'
    name = f'{run_id}-prof'
    policy = SustainedTemperature()

    try:
        wait_idle_npu2(run, policy)
        print(f'[{run_id}] NPU 2 idle. Preparing remote {remote} from {UNIFIED_REF}...', flush=True)

        ssh(
            'bash', '-c',
            f'mkdir -p {remote}/logs {remote}/mxfp4-kernel {remote}/prof_out && '
            f'if [ ! -d {remote}/sglang ]; then cp -a {UNIFIED_REF}/sglang {remote}/sglang; fi && '
            f'cp -a {UNIFIED_REF}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/ && '
            f'cp -a {UNIFIED_REF}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/ && '
            f'chmod +x {remote}/mxfp4-kernel/*.so',
            timeout=120,
        )
        local_files = ['prepare_tp1_prof_sglang.py', 'launch_tp1_prof.sh', 'bench_tp1_prof.py']
        command(
            ['scp', '-q', *[str(HERE / f) for f in local_files], f'taishan:{remote}/'],
            timeout=90,
        )
        ssh(
            'bash', '-c',
            f'sed -i "s/\\r$//" {remote}/launch_tp1_prof.sh && chmod +x {remote}/launch_tp1_prof.sh && '
            f'python3 {remote}/prepare_tp1_prof_sglang.py {remote}/sglang && '
            f'touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so',
            timeout=90,
        )
        print(f'[{run_id}] Remote patched OK. Launching single-card TP1 container on NPU 2...', flush=True)

        stop_container(name, run)
        wait_idle_npu2(run, policy)
        start_container(name, remote)

        remote_log = f'{remote}/bench_tp1_prof.log'
        pid = ssh(
            'bash', '-c',
            f'nohup python3 {remote}/bench_tp1_prof.py {remote} > {remote_log} 2>&1 < /dev/null & echo $!',
        ).strip()
        print(f'[{run_id}] Remote bench_tp1_prof.py pid={pid}', flush=True)

        deadline = time.monotonic() + 1800
        failed_err = None
        try:
            while True:
                telemetry(run, policy)
                alive = ssh('bash', '-c', f'kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD').strip() == 'ALIVE'
                if not alive:
                    break
                if not container_state(name)['Running']:
                    failed_err = f'Container {name} exited unexpectedly'
                    break
                if time.monotonic() >= deadline:
                    failed_err = 'Timed out'
                    break
                time.sleep(3)
        finally:
            ssh('bash', '-c', f'kill {pid} 2>/dev/null || true', timeout=15)
            stop_container(name, run)

        ssh('bash', '-c', f'sudo -n chmod -R a+rX {remote}/prof_out 2>/dev/null || true', timeout=30)
        for fname in ('bench_tp1_prof.log', 'prof-progress.json', 'prof-summary.json', 'prof_events_rank0.jsonl'):
            scp_back(remote, fname, run / fname)

        # Pull back CSVs directly from remote find (robust even if bench_tp1_prof saw root-owned prof_out before chmod)
        found = ssh('bash', '-c', f'find {remote}/prof_out -type f \\( -name kernel_details.csv -o -name op_statistic.csv -o -name operator_details.csv \\) 2>/dev/null || true', timeout=30)
        for line in found.splitlines():
            line = line.strip()
            if not line or not line.startswith(remote + '/'):
                continue
            rel = line[len(remote) + 1:]
            parts = Path(rel).parts  # prof_out / <tag> / rank0 / ... / filename
            if len(parts) >= 4 and parts[0] == 'prof_out':
                scp_back(remote, rel, run / 'prof_csv' / parts[1] / parts[2] / parts[-1])

        wait_idle_npu2(run, policy)
        if failed_err:
            raise RuntimeError(failed_err)
        write_json(run / 'status.json', dict(phase='complete', run_id=run_id, remote=remote, cleanup_verified=True))
        print(f'=== {run_id} COMPLETE ===', flush=True)
    except Exception as exc:
        write_json(run / 'status.json', dict(phase='failed', error=f'{type(exc).__name__}: {exc}', run_id=run_id))
        try:
            stop_container(name, run)
            wait_idle_npu2(run, policy)
        except Exception:
            pass
        raise


if __name__ == '__main__':
    main()

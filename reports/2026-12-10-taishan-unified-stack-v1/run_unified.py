"""Thermally-Guarded Orchestrator for Priority 1: Unified Full-Stack v1 (Dec 9 + P0 Closing)."""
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

FASTMETA_REF = '/data/deploy/dsv4-fastmeta-20261210-000223'
STEP0B_REF = '/data/deploy/dual-tp2-20261130-step0b-v1'
KT_SB_PY = '/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'


def command(args, timeout=90):
    r = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if r.returncode:
        raise RuntimeError(f'{args[0]} failed ({r.returncode}): {r.stderr.strip()}')
    return r.stdout.strip()


def ssh(*args, timeout=90):
    return command(['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'taishan', shlex.join(args)], timeout)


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


def wait_idle(run: Path, policy: SustainedTemperature):
    for _ in range(25):
        s = telemetry(run, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            return s
        time.sleep(2)
    s = telemetry(run, policy)
    if not all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
        raise RuntimeError('TaiShan NPU 2/5 must both be idle')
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
    for d in ('davinci2', 'davinci5', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_unified.sh')


def stop_container(name: str, run: Path):
    listing = docker('ps', '-a', '--filter', f'name=^{name}$', '--format', '{{.Names}}')
    if listing != name:
        return
    state = container_state(name)
    if state['Running']:
        docker('stop', '--time', '45', name, timeout=90)
    for _ in range(15):
        state = container_state(name)
        if not state['Running']:
            break
        time.sleep(2)
    logs = subprocess.run(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan', shlex.join(['sudo', '-n', 'docker', 'logs', name])],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60,
    )
    (run / 'unified.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / 'unified.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else (
        'unified-v1-' + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    )
    remote = f'/data/deploy/{run_id}'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    policy = SustainedTemperature()

    for py_name in ('prepare_unified_sglang.py', 'bench_unified.py'):
        compile((HERE / py_name).read_text(encoding='utf-8'), py_name, 'exec')

    print(f'=== Priority 1 (Unified Full-Stack v1): run_id={run_id} ===', flush=True)
    if container_state(ORIGINAL)['Running']:
        raise RuntimeError(f'Original container {ORIGINAL} must remain stopped')
    wait_idle(run, policy)

    slot = lambda s: {'candidate_steps': [int(s)], 'up_hysteresis': 0.0, 'down_hysteresis': 0.0, 'ceiling_coeff': 0}
    adaptive_cfg = {'1': slot(2), '2': slot(2), '3': slot(2), '4': slot(2), '8': slot(0), '9': slot(0)}
    write_json(run / 'adaptive_cfg.json', adaptive_cfg)

    ssh('mkdir', '-p', remote, f'{remote}/logs', f'{remote}/mxfp4-kernel')
    for fname in ('prepare_unified_sglang.py', 'bench_unified.py', 'launch_unified.sh'):
        command(['scp', '-q', str(HERE / fname), f'taishan:{remote}/{fname}'], timeout=60)
    command(['scp', '-q', str(run / 'adaptive_cfg.json'), f'taishan:{remote}/adaptive_cfg.json'], timeout=60)

    ssh('bash', '-lc', f"""
set -e
sed -i 's/\\r$//' {remote}/launch_unified.sh && chmod +x {remote}/launch_unified.sh
cp -af {STEP0B_REF}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/
cp -af {STEP0B_REF}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/
chmod +x {remote}/mxfp4-kernel/*.so
rm -rf {remote}/sglang && cp -a {FASTMETA_REF}/sglang {remote}/sglang
python3 {remote}/prepare_unified_sglang.py {remote}/sglang {remote}/unified-patch-manifest.json
touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so
""", timeout=180)

    name = f'{run_id}-unified'
    write_json(run / 'status.json', dict(phase='running', run_id=run_id))
    stop_container(name, run)
    wait_idle(run, policy)
    start_container(name, remote)

    remote_log = f'{remote}/unified-bench.log'
    pid = ssh(
        'bash', '-c',
        f'nohup python3 {remote}/bench_unified.py {remote} {name} > {remote_log} 2>&1 < /dev/null & echo $!',
    ).strip()
    print(f'[UNIFIED] remote bench pid={pid}', flush=True)

    deadline = time.monotonic() + 2700
    failed_err = None
    try:
        while time.monotonic() < deadline:
            telemetry(run, policy)
            alive = ssh('bash', '-c', f'kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD').strip() == 'ALIVE'
            if not alive:
                break
            st = container_state(name)
            if not st['Running']:
                failed_err = f'Container exited early with code {st.get("ExitCode")}'
                break
            time.sleep(3)
        else:
            failed_err = 'Unified v1 exceeded 2700s'
    finally:
        ssh('bash', '-c', f'kill {pid} 2>/dev/null || true', timeout=15)
        stop_container(name, run)
        final_s = wait_idle(run, policy)

    for rel in ('unified-bench.log', 'unified-summary.json', 'unified-patch-manifest.json'):
        subprocess.run(
            ['scp', '-q', f'taishan:{remote}/{rel}', str(run / rel)],
            capture_output=True, text=True, timeout=60,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )

    passed = (run / 'unified-summary.json').is_file() and failed_err is None
    thermal_samples = [json.loads(l) for l in (run / 'thermal.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    summary = dict(
        run_id=run_id,
        passed=passed,
        failed_err=failed_err,
        completed_at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        cleanup_verified=True,
        thermal=dict(
            samples=len(thermal_samples),
            npu2_max_c=max(x['cards']['2']['temperature_c'] for x in thermal_samples),
            npu5_max_c=max(x['cards']['5']['temperature_c'] for x in thermal_samples),
            min_fan_rpm=min(min(x['fans'].values()) for x in thermal_samples),
        ),
        final_cards=final_s['cards'],
        final_fans=final_s['fans'],
    )
    write_json(run / 'final-summary.json', summary)
    write_json(run / 'status.json', dict(phase='completed', run_id=run_id, passed=passed))
    print('=== Priority 1 COMPLETED ===', flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

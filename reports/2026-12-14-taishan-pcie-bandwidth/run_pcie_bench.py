"""Thermally-Guarded Orchestrator for TaiShan Bare-Metal PCIe & HBM Bandwidth Benchmark."""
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


def stop_container(name: str, run: Path):
    listing = docker('ps', '-a', '--filter', f'name=^{name}$', '--format', '{{.Names}}')
    if listing != name:
        return
    state = container_state(name)
    if state['Running']:
        docker('stop', '--time', '30', name, timeout=60)
    for _ in range(15):
        state = container_state(name)
        if not state['Running']:
            break
        time.sleep(1)
    logs = subprocess.run(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan', shlex.join(['sudo', '-n', 'docker', 'logs', name])],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60,
    )
    (run / 'pcie.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / 'pcie.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else (
        'pcie-bench-' + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    )
    remote = f'/data/deploy/{run_id}'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    policy = SustainedTemperature()

    compile((HERE / 'bench_pcie.py').read_text(encoding='utf-8'), 'bench_pcie.py', 'exec')

    print(f'=== TaiShan Bare-Metal PCIe Benchmark: run_id={run_id} ===', flush=True)
    if container_state(ORIGINAL)['Running']:
        raise RuntimeError(f'Original container {ORIGINAL} must remain stopped')
    wait_idle(run, policy)

    # Capture PCIe hardware link & topology snapshot
    hw_info = ssh('bash', '-lc', (
        'echo "=== LSPCI NPU ==="; '
        'sudo -n lspci -vv -s 0000:01:00.0 | grep -E "01:00.0|NUMA|LnkCap:|LnkSta:|MaxPayload|MaxReadReq"; '
        'echo "---"; '
        'sudo -n lspci -vv -s 0000:81:00.0 | grep -E "81:00.0|NUMA|LnkCap:|LnkSta:|MaxPayload|MaxReadReq"; '
        'echo "=== NPU-SMI TOPO ==="; '
        'npu-smi info -t topo'
    ))
    (run / 'hw-pcie-topo.txt').write_text(hw_info + '\n', encoding='utf-8')

    ssh('mkdir', '-p', remote)
    command(['scp', '-q', str(HERE / 'bench_pcie.py'), f'taishan:{remote}/bench_pcie.py'], timeout=60)

    name = f'{run_id}-pcie'
    write_json(run / 'status.json', dict(phase='running', run_id=run_id))
    stop_container(name, run)
    wait_idle(run, policy)

    args = [
        'run', '-d', '--init', '--name', name, '--restart', 'no', '--network', 'host',
        '--ipc', 'host', '--privileged', '--security-opt', 'seccomp=unconfined',
        '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864',
        '--volumes-from', ORIGINAL + ':ro',
        '-v', remote + ':/experiment:rw',
        '-e', 'ASCEND_RT_VISIBLE_DEVICES=0,1',
        '-w', '/experiment',
    ]
    for d in ('davinci2', 'davinci5', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args.extend(['--device', '/dev/' + d])
    docker(
        *args, '--entrypoint', '/bin/bash', IMAGE, '-lc',
        'source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true; '
        'python3 /experiment/bench_pcie.py /experiment/pcie-summary.json',
    )

    deadline = time.monotonic() + 600
    failed_err = None
    try:
        while time.monotonic() < deadline:
            telemetry(run, policy)
            st = container_state(name)
            if not st['Running']:
                if st.get('ExitCode', 1) != 0:
                    failed_err = f'Container exited with code {st.get("ExitCode")}'
                break
            time.sleep(3)
        else:
            failed_err = 'PCIe bench exceeded 600s'
    finally:
        stop_container(name, run)
        final_s = wait_idle(run, policy)

    subprocess.run(
        ['scp', '-q', f'taishan:{remote}/pcie-summary.json', str(run / 'pcie-summary.json')],
        capture_output=True, text=True, timeout=60,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )

    passed = (run / 'pcie-summary.json').is_file() and failed_err is None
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
    print('=== PCIE BENCHMARK COMPLETED ===', flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

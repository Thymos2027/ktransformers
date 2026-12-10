"""Thermally-Guarded Orchestrator for P0-3 (3C Dynamic Resident Overwrite A/B/C)."""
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

FULLSTACK_REF = '/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final'
TP2_REF = '/data/deploy/tp2-c96-final-20261201-v1'
STEP0B_REF = '/data/deploy/dual-tp2-20261130-step0b-v1'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'


def command(args, timeout=90):
    r = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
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
        '-v', FULLSTACK_REF + '/kt-kernel-opt/python:/opt/pypkg/kt_kernel:ro',
        '-w', '/experiment',
    ]
    for d in ('davinci2', 'davinci5', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_p0_3c.sh')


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
    (run / 'p0_3c.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / 'p0_3c.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else (
        'p0-3c-dyn-ab-' + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    )
    remote = f'/data/deploy/{run_id}'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    policy = SustainedTemperature()

    for py_name in ('patch_3c_dyn_cfg.py', 'bench_p0_3c.py'):
        compile((HERE / py_name).read_text(encoding='utf-8'), py_name, 'exec')

    print(f'=== P0-3 (3C Dynamic Resident A/B/C): run_id={run_id} ===', flush=True)
    if container_state(ORIGINAL)['Running']:
        raise RuntimeError(f'Original container {ORIGINAL} must remain stopped')
    wait_idle(run, policy)

    ssh('mkdir', '-p', remote, f'{remote}/logs')
    for fname in ('patch_3c_dyn_cfg.py', 'bench_p0_3c.py', 'launch_p0_3c.sh'):
        command(['scp', '-q', str(HERE / fname), f'taishan:{remote}/{fname}'], timeout=60)
    ssh('bash', '-lc', f"""
set -e
sed -i 's/\\r$//' {remote}/launch_p0_3c.sh && chmod +x {remote}/launch_p0_3c.sh
if [ ! -d {remote}/mxfp4-kernel-tp2 ]; then cp -a {STEP0B_REF}/mxfp4-kernel {remote}/mxfp4-kernel-tp2; fi
rm -rf {remote}/sglang_3c && cp -a {TP2_REF}/sglang {remote}/sglang_3c
python3 {remote}/patch_3c_dyn_cfg.py {remote}/sglang_3c {remote}/patch-manifest.json
""", timeout=180)

    name = f'{run_id}-p0_3c'
    write_json(run / 'status.json', dict(phase='running', run_id=run_id))
    stop_container(name, run)
    wait_idle(run, policy)
    start_container(name, remote)

    bench_proc = subprocess.Popen(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan',
         shlex.join(['python3', f'{remote}/bench_p0_3c.py', remote, name])],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    deadline = time.monotonic() + 2400
    bench_rc = None
    container_died = False
    try:
        while time.monotonic() < deadline:
            telemetry(run, policy)
            st = container_state(name)
            if not st['Running']:
                container_died = True
                print(f'[P0-3C] Container exited early with code {st.get("ExitCode")}', flush=True)
                break
            rc = bench_proc.poll()
            if rc is not None:
                bench_rc = rc
                break
            time.sleep(3)
        else:
            raise TimeoutError('P0-3C exceeded 2400s')
    finally:
        if bench_proc.poll() is None:
            bench_proc.terminate()
            try:
                out, _ = bench_proc.communicate(timeout=10)
            except Exception:
                bench_proc.kill()
                out, _ = bench_proc.communicate()
        else:
            out, _ = bench_proc.communicate()
        (run / 'p0_3c-bench.log').write_text(out or '', encoding='utf-8')
        stop_container(name, run)
        final_s = wait_idle(run, policy)

    subprocess.run(
        ['scp', '-q', f'taishan:{remote}/p0-3c-summary.json', str(run / 'p0-3c-summary.json')],
        capture_output=True, text=True, timeout=60,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    passed = (run / 'p0-3c-summary.json').is_file() and bench_rc == 0 and not container_died
    thermal_samples = [json.loads(l) for l in (run / 'thermal.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    summary = dict(
        run_id=run_id,
        passed=passed,
        bench_rc=bench_rc,
        container_died=container_died,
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
    print('=== P0-3C COMPLETED ===', flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

"""Local Thermally-Guarded Controller for Stage 0 PP2 Hardware Feasibility & Correctness Gate."""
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

PF5_REF = '/data/deploy/prefill-v5-20261210'
KT_SB_PY = '/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'


def command(args, timeout=120):
    r = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if r.returncode:
        raise RuntimeError(f'{args[0]} failed ({r.returncode}): {r.stderr.strip() or r.stdout.strip()}')
    return r.stdout.strip()


def ssh(*args, timeout=120):
    return command(['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'taishan', shlex.join(args)], timeout)


def docker(*args, timeout=120):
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
    for _ in range(15):
        s = telemetry(run, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            return s
        time.sleep(2)
    s = telemetry(run, policy)
    if not all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
        raise RuntimeError('TaiShan NPU 2 and NPU 5 are not both idle — aborting!')
    return s


def start_pp2_container(name: str, remote: str):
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
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_4way.sh', 'pp2')


def stop_container(name: str, run: Path, tag: str):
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
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    (run / f'{tag}.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / f'{tag}.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else (
        'pp2-stage0-gate-' + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    )
    remote = f'/data/deploy/{run_id}'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    policy = SustainedTemperature()

    for py_name in ('prepare_4way_sglang.py', 'gate_pp2.py'):
        compile((HERE / py_name).read_text(encoding='utf-8'), py_name, 'exec')

    print(f'=== Stage 0 PP2 Hardware Feasibility Gate: run_id={run_id} ===', flush=True)
    if container_state(ORIGINAL)['Running']:
        raise RuntimeError(f'Original container {ORIGINAL} must remain stopped')
    wait_idle(run, policy)

    ssh('mkdir', '-p', remote, f'{remote}/logs', f'{remote}/mxfp4-kernel')
    for fname in ('prepare_4way_sglang.py', 'launch_4way.sh', 'gate_pp2.py'):
        command(['scp', '-q', str(HERE / fname), f'taishan:{remote}/{fname}'], timeout=60)

    ssh('bash', '-lc', f"""
set -e
sed -i 's/\\r$//' {remote}/launch_4way.sh && chmod +x {remote}/launch_4way.sh
cp -af {PF5_REF}/kt_host_copy_v5.cpp {remote}/kt_host_copy_v5.cpp
cp -af {PF5_REF}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libmxfp4fast.so
cp -af {PF5_REF}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/libkthostcopy.so
touch {remote}/mxfp4-kernel/libkthostcopy.so.4waybuilt
chmod +x {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so
rm -rf {remote}/sglang && cp -a {PF5_REF}/sglang {remote}/sglang
python3 {remote}/prepare_4way_sglang.py {remote}/sglang {remote}/patch-4way-manifest.json
touch {remote}/mxfp4-kernel/libmxfp4fast.so
""", timeout=180)
    command(['scp', '-q', f'taishan:{remote}/patch-4way-manifest.json', str(run / 'patch-4way-manifest.json')], timeout=30)

    cname = f'{run_id}-pp2'
    write_json(run / 'status.json', dict(phase='running', stage='pp2_gate', run_id=run_id))
    stop_container(cname, run, 'pp2')
    wait_idle(run, policy)
    start_pp2_container(cname, remote)

    remote_log = f'{remote}/pp2-gate.log'
    pid = ssh(
        'bash', '-c',
        f'nohup python3 {remote}/gate_pp2.py {remote} {cname} > {remote_log} 2>&1 < /dev/null & echo $!',
    ).strip()
    print(f'[pp2_gate] remote pid={pid}, polling thermal guard every 3s...', flush=True)

    deadline = time.monotonic() + 1800
    failed_err = None
    last_lines = 0
    try:
        while time.monotonic() < deadline:
            s = telemetry(run, policy)
            alive = ssh('bash', '-c', f'kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD').strip() == 'ALIVE'
            out_txt = ssh('bash', '-c', f'cat {remote_log} 2>/dev/null || true')
            lines = out_txt.splitlines()
            if len(lines) > last_lines:
                for ln in lines[last_lines:]:
                    print(f'  {ln}', flush=True)
                last_lines = len(lines)
            if not alive:
                break
            st = container_state(cname)
            if not st['Running']:
                failed_err = f'PP2 container exited early with code {st.get("ExitCode")}'
                break
            time.sleep(3)
        else:
            failed_err = 'PP2 Stage 0 gate exceeded 1800s'
    finally:
        ssh('bash', '-c', f'kill {pid} 2>/dev/null || true', timeout=15)
        stop_container(cname, run, 'pp2')
        final_s = wait_idle(run, policy)

    for rel in ('pp2-gate.log', 'pp2-gate-summary.json'):
        subprocess.run(
            ['scp', '-q', f'taishan:{remote}/{rel}', str(run / rel)],
            capture_output=True, text=True, timeout=60,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    if failed_err or not (run / 'pp2-gate-summary.json').is_file():
        err_tail = (run / 'pp2-gate.log').read_text(encoding='utf-8', errors='replace')[-2000:] if (run / 'pp2-gate.log').is_file() else ''
        cnt_tail = (run / 'pp2.container.log').read_text(encoding='utf-8', errors='replace')[-2500:] if (run / 'pp2.container.log').is_file() else ''
        write_json(run / 'status.json', dict(phase='failed', run_id=run_id, error=failed_err))
        raise RuntimeError(f'PP2 Stage 0 Gate FAILED: {failed_err}\n--- gate.log ---\n{err_tail}\n--- container.log ---\n{cnt_tail}')

    gate_sum = json.loads((run / 'pp2-gate-summary.json').read_text(encoding='utf-8'))
    thermal_samples = [json.loads(l) for l in (run / 'thermal.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    gate_sum['thermal'] = dict(
        samples=len(thermal_samples),
        npu2_max_c=max(x['cards']['2']['temperature_c'] for x in thermal_samples),
        npu5_max_c=max(x['cards']['5']['temperature_c'] for x in thermal_samples),
        min_fan_rpm=min(min(x['fans'].values()) for x in thermal_samples),
        final_cards=final_s['cards'],
    )
    write_json(run / 'pp2-gate-summary.json', gate_sum)
    write_json(run / 'status.json', dict(phase='completed', run_id=run_id, passed=True))
    print('=== Stage 0 PP2 Gate PASSED & Remote Cleaned Up ===', flush=True)


if __name__ == '__main__':
    main()

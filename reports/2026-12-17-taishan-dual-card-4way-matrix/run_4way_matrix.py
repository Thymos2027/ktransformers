"""Local Thermally-Guarded Orchestrator for the Dual-Card 4-Way Parallelism Full Matrix (PP2 / TP2 / EP2 / DP2)."""
from __future__ import annotations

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
TOPOLOGIES = ('pp2', 'tp2', 'ep2', 'dp2')


def command(args, timeout: int = 120) -> str:
    r = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if r.returncode:
        raise RuntimeError(f'{args[0]} failed ({r.returncode}): {r.stderr.strip() or r.stdout.strip()}')
    return r.stdout.strip()


def ssh(*args, timeout: int = 120) -> str:
    return command(['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'taishan', shlex.join(args)], timeout)


def docker(*args, timeout: int = 120) -> str:
    return ssh('sudo', '-n', 'docker', *args, timeout=timeout)


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def container_state(name: str) -> dict:
    return json.loads(docker('inspect', '--format', '{{json .State}}', name))


def telemetry(run: Path, policy: SustainedTemperature) -> dict:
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


def wait_idle(run: Path, policy: SustainedTemperature) -> dict:
    for _ in range(20):
        s = telemetry(run, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            return s
        time.sleep(2)
    s = telemetry(run, policy)
    if not all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
        raise RuntimeError('TaiShan NPU 2 and NPU 5 must both be idle before launching!')
    return s


def start_mode_container(name: str, mode: str, remote: str, cpuset: str | None = None) -> str:
    args = [
        'run', '-d', '--init', '--name', name, '--restart', 'no', '--network', 'host',
        '--ipc', 'host', '--privileged', '--security-opt', 'seccomp=unconfined',
    ]
    if cpuset:
        args.append(f'--cpuset-cpus={cpuset}')
    args.extend([
        '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864',
        '--volumes-from', ORIGINAL + ':ro',
        '-v', remote + ':/experiment:rw',
        '-v', KT_SB_PY + ':/opt/pypkg/kt_kernel:ro',
        '-w', '/experiment',
    ])
    for d in ('davinci2', 'davinci5', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_4way.sh', mode)


def stop_container(name: str, run: Path, tag: str) -> None:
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


def run_topology(run_id: str, remote: str, run: Path, policy: SustainedTemperature, topo: str, pp_mb_policy: str) -> dict:
    cached = run / f'{topo}-summary.json'
    if cached.is_file():
        old = json.loads(cached.read_text(encoding='utf-8'))
        if old.get('passed'):
            print(f'=== Skipping already-passed topology {topo} ===', flush=True)
            return old

    write_json(run / 'status.json', dict(phase='running', stage=topo, run_id=run_id))
    print(f'=== Starting Topology: {topo.upper()} ===', flush=True)

    if topo == 'dp2':
        c_r0 = f'{run_id}-dp2-r0'
        c_r1 = f'{run_id}-dp2-r1'
        cnames = [('dp2_r0', c_r0, '0-63'), ('dp2_r1', c_r1, '64-127')]
        bench_cmd = f'python3 {remote}/bench_4way_matrix.py {remote} dp2 {c_r0} {c_r1}'
    else:
        c_main = f'{run_id}-{topo}'
        cnames = [(topo, c_main, None)]
        extra = f' {pp_mb_policy}' if topo == 'pp2' else ''
        bench_cmd = f'python3 {remote}/bench_4way_matrix.py {remote} {topo} {c_main}{extra}'

    for tag, cname, _ in cnames:
        stop_container(cname, run, tag)
    wait_idle(run, policy)
    for mode, cname, cpuset in cnames:
        start_mode_container(cname, mode, remote, cpuset=cpuset)

    remote_log = f'{remote}/{topo}-bench.log'
    pid = ssh('bash', '-c', f'nohup {bench_cmd} > {remote_log} 2>&1 < /dev/null & echo $!').strip()
    print(f'[{topo}] remote bench pid={pid}', flush=True)

    deadline = time.monotonic() + 3000
    failed_err = None
    last_lines = 0
    try:
        while time.monotonic() < deadline:
            telemetry(run, policy)
            alive = ssh('bash', '-c', f'kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD').strip() == 'ALIVE'
            out_txt = ssh('bash', '-c', f'cat {remote_log} 2>/dev/null || true')
            lines = out_txt.splitlines()
            if len(lines) > last_lines:
                for ln in lines[last_lines:]:
                    print(f'  {ln}', flush=True)
                last_lines = len(lines)
            if not alive:
                break
            for _, cname, _ in cnames:
                st = container_state(cname)
                if not st['Running']:
                    failed_err = f'Container {cname} exited early with code {st.get("ExitCode")}'
                    break
            if failed_err:
                break
            time.sleep(3)
        else:
            failed_err = f'Topology {topo} exceeded 3000s'
    finally:
        ssh('bash', '-c', f'kill {pid} 2>/dev/null || true', timeout=15)
        for tag, cname, _ in cnames:
            stop_container(cname, run, tag)
        wait_idle(run, policy)

    for rel in (f'{topo}-bench.log', f'{topo}-summary.json', f'{topo}-partial.json'):
        subprocess.run(
            ['scp', '-q', f'taishan:{remote}/{rel}', str(run / rel)],
            capture_output=True, text=True, timeout=60,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    if failed_err or not (run / f'{topo}-summary.json').is_file():
        tail = (run / f'{topo}-bench.log').read_text(encoding='utf-8', errors='replace')[-2000:] if (run / f'{topo}-bench.log').is_file() else ''
        write_json(run / 'status.json', dict(phase='failed', stage=topo, run_id=run_id, error=failed_err))
        raise RuntimeError(f'Topology {topo} failed: {failed_err}\n{tail}')
    return json.loads((run / f'{topo}-summary.json').read_text(encoding='utf-8'))


def main():
    pp_mb_policy = sys.argv[1] if len(sys.argv) > 1 else 'pipelined'
    run_id = sys.argv[2] if len(sys.argv) > 2 else (
        'dual-4way-matrix-' + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    )
    remote = f'/data/deploy/{run_id}'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    policy = SustainedTemperature()

    for py_name in ('prepare_4way_sglang.py', 'bench_4way_matrix.py'):
        compile((HERE / py_name).read_text(encoding='utf-8'), py_name, 'exec')

    print(f'=== Dual-Card 4-Way Full Matrix: run_id={run_id} pp_mb_policy={pp_mb_policy} ===', flush=True)
    if container_state(ORIGINAL)['Running']:
        raise RuntimeError(f'Original container {ORIGINAL} must remain stopped')
    wait_idle(run, policy)

    ssh('mkdir', '-p', remote, f'{remote}/logs', f'{remote}/mxfp4-kernel')
    for fname in ('prepare_4way_sglang.py', 'launch_4way.sh', 'bench_4way_matrix.py'):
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

    results = {}
    for topo in TOPOLOGIES:
        results[topo] = run_topology(run_id, remote, run, policy, topo, pp_mb_policy)

    subprocess.run(
        ['scp', '-q', f'taishan:{remote}/frozen-4way-workloads.json', str(run / 'frozen-4way-workloads.json')],
        capture_output=True, text=True, timeout=60,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )

    final_s = wait_idle(run, policy)
    thermal_samples = [json.loads(l) for l in (run / 'thermal.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    final_summary = dict(
        run_id=run_id,
        passed=True,
        pp_mb_policy=pp_mb_policy,
        completed_at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        topologies={k: dict(
            startup_seconds=v['startup_seconds'],
            idle_hbm=v['idle_hbm'],
            overall_peak_hbm_mb=v['overall_peak_hbm_mb'],
            long_16k=v['long_16k'],
            wave_count=len(v['waves']),
        ) for k, v in results.items()},
        thermal=dict(
            samples=len(thermal_samples),
            npu2_max_c=max(x['cards']['2']['temperature_c'] for x in thermal_samples),
            npu5_max_c=max(x['cards']['5']['temperature_c'] for x in thermal_samples),
            min_fan_rpm=min(min(x['fans'].values()) for x in thermal_samples),
            final_cards=final_s['cards'],
            final_fans=final_s['fans'],
        ),
        cleanup_verified=True,
    )
    write_json(run / 'final-summary.json', final_summary)
    write_json(run / 'status.json', dict(phase='completed', run_id=run_id, passed=True))
    print('=== ALL 4 TOPOLOGIES (PP2 / TP2 / EP2 / DP2) FULL MATRIX COMPLETED & CLEANED UP ===', flush=True)


if __name__ == '__main__':
    main()

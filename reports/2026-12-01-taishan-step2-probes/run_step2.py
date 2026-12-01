"""Local Thermally-Guarded Orchestrator for Step 2 (Probe 2B + Probe 2A) on TaiShan.

Executes sequentially under 3-second NPU thermal (<90C/10s) and fan (>=4500 RPM x4) guard:
  1. Preflight: syntax check, SSH connectivity, NPU 2 & NPU 5 idle check, original container
     dsv4-kt-20261104 stopped check, isolated SGLang tree copy + prepare_probe2a_sglang.py patch.
  2. Probe 2B (container 'probe_2b'): qlen = 1/2/3/4/8/12/16 CPU MoE forward_one vs forward_many
     ABBA subprocess benchmark across 8 real GGUF layers (DDR4-Cold + L3-Hot + 43L NPUGraph).
  3. Probe 2A (container 'probe_2a'): Same-container warm [1,7] vs [8] coalescing ABBA + window
     sweep + exact pinned-buffer physical page placement audit (numa_maps + SYS_move_pages).
  4. Cleanup & Postflight: container removal, artifact retrieval, NPU 2 & NPU 5 idle verification.
"""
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
STEP0B_REF = '/data/deploy/dual-tp2-20261130-step0b-v1'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'


def command(args, timeout=60):
    result = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed ({result.returncode}): {result.stderr.strip()}')
    return result.stdout.strip()


def ssh(*args, timeout=60):
    return command(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'taishan', shlex.join(args)],
        timeout,
    )


def docker(*args, timeout=60):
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


def assert_idle(sample):
    if not all(f'No running processes found in NPU {n}' in sample['npu_raw'] for n in (2, 5)):
        raise RuntimeError('TaiShan NPU 2/5 must both be idle')


def wait_idle(run: Path, policy: SustainedTemperature):
    for _ in range(18):
        s = telemetry(run, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            return s
        time.sleep(2)
    s = telemetry(run, policy)
    assert_idle(s)
    return s


def start_container(name: str, phase: str, remote: str):
    args = [
        'run', '-d', '--init', '--name', name, '--restart', 'no', '--network', 'host',
        '--ipc', 'host', '--privileged', '--security-opt', 'seccomp=unconfined',
        '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864',
        '--volumes-from', ORIGINAL + ':ro',
        '-v', remote + ':/experiment:rw',
        '-v', FULLSTACK_REF + '/kt-kernel-opt/python:/opt/pypkg/kt_kernel:ro',
        '-w', '/experiment',
    ]
    devs = (
        ('davinci2', 'davinci_manager', 'devmm_svm', 'hisi_hdc')
        if phase == 'probe_2b'
        else ('davinci2', 'davinci5', 'davinci_manager', 'devmm_svm', 'hisi_hdc')
    )
    for d in devs:
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_step2.sh', phase)


def stop_container(name: str, run: Path, phase: str):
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
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan', shlex.join(['sudo', '-n', 'docker', 'logs', name])],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60,
    )
    (run / f'{phase}.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / f'{phase}.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def scp_to(local_path: Path, remote_dst: str):
    command(['scp', '-q', str(local_path), f'taishan:{remote_dst}'], timeout=60)


def scp_back(remote: str, rel: str, dst_path: Path):
    subprocess.run(
        ['scp', '-q', f'taishan:{remote}/{rel}', str(dst_path)],
        capture_output=True, text=True, timeout=60,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )


def run_probe_2b(run_id: str, remote: str, run: Path, policy: SustainedTemperature):
    cached = run / 'probe2b-summary.json'
    if cached.is_file():
        old = json.loads(cached.read_text(encoding='utf-8'))
        if old.get('passed'):
            print('=== Skipping already-passed Probe 2B (checkpoint resume) ===', flush=True)
            return old

    phase = 'probe_2b'
    name = f'{run_id}-{phase}'
    write_json(run / 'status.json', dict(phase='running', current_phase=phase, run_id=run_id))
    print('=== Starting Probe 2B (CPU MoE qlen=1..16 Path Crossover) ===', flush=True)
    stop_container(name, run, phase)
    wait_idle(run, policy)
    start_container(name, phase, remote)

    deadline = time.monotonic() + 1200
    exit_code = None
    try:
        while True:
            telemetry(run, policy)
            st = container_state(name)
            if not st['Running']:
                exit_code = int(st.get('ExitCode', 1))
                break
            if time.monotonic() >= deadline:
                raise RuntimeError('Probe 2B timed out after 1200s')
            time.sleep(3)
    finally:
        stop_container(name, run, phase)

    scp_back(remote, 'probe2b-summary.json', run / 'probe2b-summary.json')
    wait_idle(run, policy)
    if exit_code != 0 or not (run / 'probe2b-summary.json').is_file():
        tail = (run / f'{phase}.container.log').read_text(encoding='utf-8', errors='replace')[-2000:]
        raise RuntimeError(f'Probe 2B failed (exit={exit_code}):\n{tail}')
    res = json.loads((run / 'probe2b-summary.json').read_text(encoding='utf-8'))
    print(f'[probe_2b] PASSED={res["passed"]} crossovers={res["crossovers"]}', flush=True)
    return res


def run_probe_2a(run_id: str, remote: str, run: Path, policy: SustainedTemperature):
    cached = run / 'probe2a-summary.json'
    if cached.is_file():
        old = json.loads(cached.read_text(encoding='utf-8'))
        if old.get('passed'):
            print('=== Skipping already-passed Probe 2A (checkpoint resume) ===', flush=True)
            return old

    phase = 'probe_2a'
    name = f'{run_id}-{phase}'
    write_json(run / 'status.json', dict(phase='running', current_phase=phase, run_id=run_id))
    print('=== Starting Probe 2A (Warm [1,7] vs [8] Coalescing & Pinned NUMA Audit) ===', flush=True)
    stop_container(name, run, phase)
    wait_idle(run, policy)
    start_container(name, phase, remote)

    remote_log = f'{remote}/probe2a-bench.log'
    pid = ssh(
        'bash', '-c',
        f'nohup python3 {remote}/bench_2a.py {remote} {name} > {remote_log} 2>&1 < /dev/null & echo $!',
    ).strip()
    print(f'[probe_2a] remote client pid={pid}', flush=True)

    deadline = time.monotonic() + 3300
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
                failed_err = 'Probe 2A timed out after 3300s'
                break
            time.sleep(3)
    finally:
        ssh('bash', '-c', f'kill {pid} 2>/dev/null || true', timeout=15)
        stop_container(name, run, phase)

    for rel, local_name in (
        ('probe2a-bench.log', 'probe2a-bench.log'),
        ('probe2a-progress.json', 'probe2a-progress.json'),
        ('probe2a-startup.json', 'probe2a-startup.json'),
        ('probe2a-pinned-numa.json', 'probe2a-pinned-numa.json'),
        ('probe2a-summary.json', 'probe2a-summary.json'),
        ('logs/pinned_numa_rank0.json', 'pinned_numa_rank0.json'),
        ('logs/pinned_numa_rank1.json', 'pinned_numa_rank1.json'),
    ):
        scp_back(remote, rel, run / local_name)
    wait_idle(run, policy)

    if failed_err:
        tail = (run / 'probe2a-bench.log').read_text(encoding='utf-8', errors='replace')[-2000:] if (run / 'probe2a-bench.log').is_file() else ''
        raise RuntimeError(f'{failed_err}\n{tail}')
    prog = json.loads((run / 'probe2a-progress.json').read_text(encoding='utf-8')) if (run / 'probe2a-progress.json').is_file() else {}
    if prog.get('step') != 'complete':
        tail = (run / 'probe2a-bench.log').read_text(encoding='utf-8', errors='replace')[-2000:] if (run / 'probe2a-bench.log').is_file() else ''
        raise RuntimeError(f'Probe 2A incomplete ({prog}):\n{tail}')
    res = json.loads((run / 'probe2a-summary.json').read_text(encoding='utf-8'))
    print(f'[probe_2a] PASSED={res["passed"]}', flush=True)
    return res


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else 'step2-probes-20261201-v1'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    remote = f'/data/deploy/{run_id}'
    policy = SustainedTemperature()

    # 1. Local syntax compile check
    for py_name in ('probe_2b_cpu_moe_qlen.py', 'kt_prefill_opt.py', 'prepare_probe2a_sglang.py', 'bench_2a.py'):
        compile((HERE / py_name).read_text(encoding='utf-8'), py_name, 'exec')

    # 2. Telemetry & original container preflight
    s0 = telemetry(run, policy)
    assert_idle(s0)
    orig_st = container_state(ORIGINAL)
    if orig_st['Running']:
        raise RuntimeError(f'Original container {ORIGINAL} is running; aborting')

    # 3. Stage remote workspace & patch isolated SGLang copy
    ssh('mkdir', '-p', f'{remote}/patch', f'{remote}/logs', f'{remote}/mxfp4-kernel')
    for fname in ('kt_prefill_opt.py', 'mxfp4_fused_fast.cpp', 'kt_host_copy.cpp', 'prepare_probe2a_sglang.py'):
        scp_to(HERE / fname, f'{remote}/patch/{fname}')
    for fname in ('probe_2b_cpu_moe_qlen.py', 'bench_2a.py', 'launch_step2.sh'):
        scp_to(HERE / fname, f'{remote}/{fname}')

    ssh(
        'bash', '-c',
        f'sed -i "s/\\r$//" {remote}/launch_step2.sh && chmod +x {remote}/launch_step2.sh && '
        f'cp -af {STEP0B_REF}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/ && '
        f'cp -af {STEP0B_REF}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/ && '
        f'chmod +x {remote}/mxfp4-kernel/*.so && '
        f'rm -rf {remote}/sglang && cp -a {FULLSTACK_REF}/sglang {remote}/sglang && '
        f'python3 {remote}/patch/prepare_probe2a_sglang.py {remote}/sglang {remote}/patch && '
        f'touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so',
        timeout=180,
    )
    scp_back(remote, 'probe2a-patch-manifest.json', run / 'probe2a-patch-manifest.json')

    # 4. Run Probe 2B then Probe 2A
    res_2b = run_probe_2b(run_id, remote, run, policy)
    res_2a = run_probe_2a(run_id, remote, run, policy)

    # 5. Final thermal summary & idle postflight
    s_end = wait_idle(run, policy)
    thermal_samples = [
        json.loads(line)
        for line in (run / 'thermal.jsonl').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    max_t2 = max(x['cards']['2']['temperature_c'] for x in thermal_samples if '2' in x['cards'])
    max_t5 = max(x['cards']['5']['temperature_c'] for x in thermal_samples if '5' in x['cards'])
    min_fan = min(min(x['fans'].values()) for x in thermal_samples if x['fans'])

    final = dict(
        passed=bool(res_2b.get('passed') and res_2a.get('passed')),
        run_id=run_id,
        thermal_summary=dict(
            samples=len(thermal_samples),
            npu2_max_temp_c=max_t2,
            npu5_max_temp_c=max_t5,
            min_fan_rpm=min_fan,
            postflight_npu_idle=True,
        ),
        probe_2b_crossovers=res_2b['crossovers'],
        probe_2a_abba_means=res_2a['abba_comparison']['means'],
    )
    write_json(run / 'final-summary.json', final)
    write_json(run / 'status.json', dict(phase='complete', passed=final['passed'], run_id=run_id))
    print(json.dumps(final, indent=2), flush=True)


if __name__ == '__main__':
    main()

"""Local guarded runner for single-variable TP2/K64 kt-cpuinfer sweep: 80 / 96 / 112 / 128."""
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
SWEEP_VALUES = [80, 96, 112, 128]


def command(args, timeout=30):
    result = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed ({result.returncode}): {result.stderr.strip()}')
    return result.stdout.strip()


def ssh(*args, timeout=30):
    return command(['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
                    'taishan', shlex.join(args)], timeout)


def docker(*args, timeout=30):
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
    for _ in range(15):
        s = telemetry(run, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            return s
        time.sleep(2)
    s = telemetry(run, policy)
    assert_idle(s)
    return s


def start_container(name: str, cpuinfer: int, remote: str):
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
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch.sh', str(cpuinfer))


def stop_container(name: str, run: Path, phase: str):
    listing = docker('ps', '-a', '--filter', f'name=^{name}$', '--format', '{{.Names}}')
    if listing != name:
        return
    state = container_state(name)
    if state['Running']:
        docker('stop', '--time', '45', name, timeout=75)
    for _ in range(15):
        state = container_state(name)
        if not state['Running']:
            break
        time.sleep(2)
    logs = subprocess.run(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan',
         shlex.join(['sudo', '-n', 'docker', 'logs', name])],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60,
    )
    (run / f'{phase}.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / f'{phase}.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def run_phase(run_id: str, remote: str, run: Path, policy: SustainedTemperature, cpuinfer: int):
    phase = f'cpu_{cpuinfer}'
    name = f'{run_id}-{phase}'
    print(f'=== Starting {phase} (TP2/K64 kt-cpuinfer={cpuinfer}) ===', flush=True)
    start_container(name, cpuinfer, remote)
    remote_log = f'{remote}/{phase}-bench.log'
    pid = ssh(
        'bash', '-c',
        f'nohup python3 {remote}/bench_client.py {remote} {name} {cpuinfer} '
        f'> {remote_log} 2>&1 < /dev/null & echo $!',
    ).strip()
    print(f'[{phase}] remote client pid={pid}', flush=True)

    deadline = time.monotonic() + 2400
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
                failed_err = f'Phase {phase} timed out'
                break
            time.sleep(3)
    finally:
        ssh('bash', '-c', f'kill {pid} 2>/dev/null || true', timeout=15)
        stop_container(name, run, phase)

    for suffix in (f'{phase}-bench.log', f'{phase}-progress.json', f'{phase}-startup.json', f'{phase}-summary.json'):
        subprocess.run(
            ['scp', '-q', f'taishan:{remote}/{suffix}', str(run / suffix)],
            capture_output=True, text=True, timeout=60,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    wait_idle(run, policy)

    if failed_err:
        raise RuntimeError(failed_err)
    prog = json.loads((run / f'{phase}-progress.json').read_text(encoding='utf-8'))
    if prog.get('step') != 'complete':
        tail = (run / f'{phase}-bench.log').read_text(encoding='utf-8', errors='replace')[-1500:]
        raise RuntimeError(f'Phase {phase} incomplete ({prog}):\n{tail}')
    res = json.loads((run / f'{phase}-summary.json').read_text(encoding='utf-8'))
    s1k = res['singles']['warm_1k_1000']
    s4k = res['singles']['warm_4k_1000']
    wb8 = res['waves']['formal_b8']
    print(
        f'[{phase}] PASSED={res["passed"]} | 1K s400={s1k["steady_400_tps"]} (TTFT={s1k["ttft_seconds"]}s) | '
        f'4K s400={s4k["steady_400_tps"]} (TTFT={s4k["ttft_seconds"]}s) | '
        f'B=8 e2e={wb8["e2e_output_tps"]} agg={wb8["agg_decode_tps"]} srv={wb8["server_decode_tps_median"]} psi={wb8["cpu_psi_some_pct"]}%',
        flush=True,
    )
    return res


def summarize_sweep(results: dict):
    base = results['cpu_80']
    table = {}
    bit_exact = {}
    for c in SWEEP_VALUES:
        p = f'cpu_{c}'
        r = results[p]
        s1, s4 = r['singles']['warm_1k_1000'], r['singles']['warm_4k_1000']
        w4, w8 = r['waves']['formal_b4'], r['waves']['formal_b8']
        table[p] = dict(
            kt_cpuinfer=c,
            threads_per_numa=c // 4,
            bind_warnings=r['startup']['bind_warnings_count'],
            w1k_ttft_s=s1['ttft_seconds'],
            w1k_tpot_ms=s1['tpot_ms'],
            w1k_s200_tps=s1['steady_200_tps'],
            w1k_s400_tps=s1['steady_400_tps'],
            w1k_psi_pct=s1['cpu_psi_some_pct'],
            w4k_ttft_s=s4['ttft_seconds'],
            w4k_tpot_ms=s4['tpot_ms'],
            w4k_s200_tps=s4['steady_200_tps'],
            w4k_s400_tps=s4['steady_400_tps'],
            w4k_psi_pct=s4['cpu_psi_some_pct'],
            b4_e2e_tps=w4['e2e_output_tps'],
            b4_agg_dec_tps=w4['agg_decode_tps'],
            b4_srv_dec_tps=w4['server_decode_tps_median'],
            b4_ttft_med_s=w4['ttft_median_s'],
            b4_psi_pct=w4['cpu_psi_some_pct'],
            b8_e2e_tps=w8['e2e_output_tps'],
            b8_agg_dec_tps=w8['agg_decode_tps'],
            b8_srv_dec_tps=w8['server_decode_tps_median'],
            b8_ttft_med_s=w8['ttft_median_s'],
            b8_psi_pct=w8['cpu_psi_some_pct'],
        )
        bit_exact[p] = dict(
            w1k_ids_match=(s1['output_ids_sha256'] == base['singles']['warm_1k_1000']['output_ids_sha256']),
            w1k_res_match=(s1['resident_digest_sha256'] == base['singles']['warm_1k_1000']['resident_digest_sha256']),
            w4k_ids_match=(s4['output_ids_sha256'] == base['singles']['warm_4k_1000']['output_ids_sha256']),
            w4k_res_match=(s4['resident_digest_sha256'] == base['singles']['warm_4k_1000']['resident_digest_sha256']),
        )
    return dict(table=table, bit_exact_vs_cpu80=bit_exact)


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else 'tp2-cpuinfer-sweep-20261130-v1'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    remote = f'/data/deploy/{run_id}'
    policy = SustainedTemperature()

    assert_idle(telemetry(run, policy))

    ssh(
        'bash', '-c',
        f'rm -rf {remote} && mkdir -p {remote}/logs {remote}/mxfp4-kernel && '
        f'cp -a {FULLSTACK_REF}/sglang {remote}/sglang && '
        f'cp -a {STEP0B_REF}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/ && '
        f'cp -a {STEP0B_REF}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/ && '
        f'chmod +x {remote}/mxfp4-kernel/*.so',
        timeout=120,
    )
    upload = [
        'prepare_tp2_sglang.py', 'kt_prefill_opt.py', 'mxfp4_fused_fast.cpp', 'kt_host_copy.cpp',
        'launch.sh', 'bench_client.py', 'public-workloads.json',
    ]
    command(['scp', '-q', *[str(HERE / f) for f in upload], f'taishan:{remote}/'], timeout=90)
    ssh(
        'bash', '-c',
        f'sed -i "s/\\r$//" {remote}/launch.sh && chmod +x {remote}/launch.sh && '
        f'python3 {remote}/prepare_tp2_sglang.py {remote}/sglang {remote} && '
        f'touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so',
        timeout=60,
    )
    print(f'[{run_id}] remote TP2 sweep workspace prepared OK', flush=True)

    results = {}
    for c in SWEEP_VALUES:
        results[f'cpu_{c}'] = run_phase(run_id, remote, run, policy, c)

    summary = summarize_sweep(results)
    all_passed = all(r['passed'] for r in results.values())
    write_json(run / 'summary.json', dict(
        passed=all_passed, run_id=run_id, sweep_values=SWEEP_VALUES,
        summary=summary, results=results,
    ))
    write_json(run / 'status.json', dict(
        phase='complete', run_id=run_id, remote=remote, cleanup_verified=True,
    ))
    print('=== TP2/K64 KT-CPUINFER SWEEP COMPLETE ===')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()

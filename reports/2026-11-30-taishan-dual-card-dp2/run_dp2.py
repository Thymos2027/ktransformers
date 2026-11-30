"""Local guarded runner for Socket-isolated DP2 dual-replica benchmark on TaiShan:
  - Container r0: NPU 2 (/dev/davinci2), --cpuset-cpus=0-63, NUMA 0,1, port 18082
  - Container r1: NPU 5 (/dev/davinci5), --cpuset-cpus=64-127, NUMA 2,3, port 18083
Monitors thermal/fan policy continuously, collects all artifacts, stops & removes both containers,
asserts NPU 2 & 5 idle, and compares directly vs TP2/K64, EP2/K64, and TP1/K28.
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


def start_replica(name: str, replica: str, remote: str):
    cpuset = '0-63' if replica == 'r0' else '64-127'
    args = [
        'run', '-d', '--init', '--name', name, '--restart', 'no', '--network', 'host',
        '--ipc', 'host', '--privileged', '--security-opt', 'seccomp=unconfined',
        f'--cpuset-cpus={cpuset}',
        '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864',
        '--volumes-from', ORIGINAL + ':ro',
        '-v', remote + ':/experiment:rw',
        '-v', FULLSTACK_REF + '/kt-kernel-opt/python:/opt/pypkg/kt_kernel:ro',
        '-w', '/experiment',
    ]
    for d in ('davinci2', 'davinci5', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch.sh', replica)


def stop_container(name: str, run: Path, tag: str):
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
    (run / f'{tag}.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / f'{tag}.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def wait_idle(run: Path, policy: SustainedTemperature):
    for _ in range(15):
        s = telemetry(run, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            return s
        time.sleep(2)
    s = telemetry(run, policy)
    assert_idle(s)
    return s


def build_comparison(dp2_summary: dict):
    dp_w = {w['tag']: w for w in dp2_summary['waves']}
    s2c_path = HERE.parent / '2026-11-30-taishan-dual-card-tp2-step2c/runs/dual-tp2-20261130-step2c-v3/summary.json'
    ep2_path = HERE.parent / '2026-11-30-taishan-dual-card-ep2/runs/dual-ep2-20261130-v3/summary.json'
    tp2_w, tp1_w, ep2_w = {}, {}, {}
    if s2c_path.is_file():
        s2c = json.loads(s2c_path.read_text(encoding='utf-8'))['results']
        tp2_w = {w['tag']: w for w in s2c['tp2k64_conc']['waves']}
        tp1_w = {w['tag']: w for w in s2c['tp1k28_conc']['waves']}
    if ep2_path.is_file():
        ep2_w = {w['tag']: w for w in json.loads(ep2_path.read_text(encoding='utf-8'))['results']['ep2k64_conc']['waves']}

    comp = {}
    for tag in ('formal_b1', 'formal_b2', 'formal_b4', 'formal_b8', 'formal_b16'):
        if tag not in dp_w:
            continue
        d = dp_w[tag]
        row = dict(
            batch_size=d['batch_size'],
            dp2_e2e_tps=d['e2e_output_tps'],
            dp2_agg_dec_tps=d['agg_decode_tps'],
            dp2_srv_dec_sum=d['server_decode_tps_sum'],
            dp2_ttft_med_s=d['ttft_median_s'],
            dp2_per_req_tps=d['per_req_median_tps'],
        )
        if tag in tp2_w:
            t = tp2_w[tag]
            row.update(
                tp2_e2e_tps=t['e2e_output_tps'],
                e2e_vs_tp2=round(d['e2e_output_tps'] / t['e2e_output_tps'], 3),
                tp2_agg_dec_tps=t['agg_decode_tps'],
                agg_dec_vs_tp2=round(d['agg_decode_tps'] / t['agg_decode_tps'], 3),
                tp2_ttft_med_s=t['ttft_median_s'],
            )
        if tag in tp1_w:
            s = tp1_w[tag]
            row.update(
                tp1_e2e_tps=s['e2e_output_tps'],
                e2e_vs_tp1=round(d['e2e_output_tps'] / s['e2e_output_tps'], 3),
                tp1_agg_dec_tps=s['agg_decode_tps'],
                agg_dec_vs_tp1=round(d['agg_decode_tps'] / s['agg_decode_tps'], 3),
            )
        if tag in ep2_w:
            e = ep2_w[tag]
            row.update(ep2_e2e_tps=e['e2e_output_tps'], ep2_agg_dec_tps=e['agg_decode_tps'])
        comp[tag] = row
    return comp


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else 'dual-dp2-20261130-v1'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    remote = f'/data/deploy/{run_id}'
    policy = SustainedTemperature()

    sample0 = telemetry(run, policy)
    assert_idle(sample0)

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
        'prepare_dp2_sglang.py', 'kt_prefill_opt.py', 'mxfp4_fused_fast.cpp', 'kt_host_copy.cpp',
        'launch.sh', 'bench_client_dp2.py', 'public-workloads.json',
    ]
    command(['scp', '-q', *[str(HERE / f) for f in upload], f'taishan:{remote}/'], timeout=90)
    ssh(
        'bash', '-c',
        f'sed -i "s/\\r$//" {remote}/launch.sh && chmod +x {remote}/launch.sh && '
        f'python3 {remote}/prepare_dp2_sglang.py {remote}/sglang {remote} && '
        f'touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so',
        timeout=60,
    )
    command(['scp', '-q', f'taishan:{remote}/dp2-patch-manifest.json', str(run / 'dp2-patch-manifest.json')], timeout=30)
    print(f'[{run_id}] remote DP2 SGLang tree patched OK', flush=True)

    c_r0 = f'{run_id}-r0'
    c_r1 = f'{run_id}-r1'
    print(f'=== Starting isolated DP2 replicas: {c_r0} (NPU2/Socket0) & {c_r1} (NPU5/Socket1) ===', flush=True)
    start_replica(c_r0, 'r0', remote)
    start_replica(c_r1, 'r1', remote)

    remote_client_log = f'{remote}/dp2-bench.log'
    pid = ssh(
        'bash', '-c',
        f'nohup python3 {remote}/bench_client_dp2.py {remote} {c_r0} {c_r1} '
        f'> {remote_client_log} 2>&1 < /dev/null & echo $!',
    ).strip()
    print(f'[dp2] remote client pid={pid}', flush=True)

    deadline = time.monotonic() + 2700
    failed_err = None
    try:
        while True:
            telemetry(run, policy)
            alive = ssh('bash', '-c', f'kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD').strip() == 'ALIVE'
            if not alive:
                break
            if not container_state(c_r0)['Running']:
                failed_err = f'Container {c_r0} exited unexpectedly'
                break
            if not container_state(c_r1)['Running']:
                failed_err = f'Container {c_r1} exited unexpectedly'
                break
            if time.monotonic() >= deadline:
                failed_err = 'DP2 benchmark timed out'
                break
            time.sleep(3)
    finally:
        ssh('bash', '-c', f'kill {pid} 2>/dev/null || true', timeout=15)
        stop_container(c_r0, run, 'dp2_r0')
        stop_container(c_r1, run, 'dp2_r1')

    for suffix in (
        'dp2-bench.log', 'dp2-progress.json', 'dp2-summary.json', 'dp2-server-info.json',
        'dp2-startup-audit.json', 'dp2-isolation-audit.json', 'dp2-functional.json', 'dp2-hbm-after-load.json',
    ):
        subprocess.run(
            ['scp', '-q', f'taishan:{remote}/{suffix}', str(run / suffix)],
            capture_output=True, text=True, timeout=60,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    wait_idle(run, policy)

    if failed_err:
        raise RuntimeError(failed_err)
    prog = json.loads((run / 'dp2-progress.json').read_text(encoding='utf-8'))
    if prog.get('step') != 'complete':
        tail = (run / 'dp2-bench.log').read_text(encoding='utf-8', errors='replace')[-2000:] if (run / 'dp2-bench.log').is_file() else ''
        raise RuntimeError(f'DP2 incomplete ({prog}):\n{tail}')

    dp2_summary = json.loads((run / 'dp2-summary.json').read_text(encoding='utf-8'))
    comparison = build_comparison(dp2_summary)
    write_json(run / 'summary.json', dict(
        passed=dp2_summary['passed'],
        run_id=run_id,
        comparison=comparison,
        results=dp2_summary,
    ))
    write_json(run / 'status.json', dict(
        phase='complete', run_id=run_id, remote=remote, cleanup_verified=True,
    ))
    print('=== SOCKET-ISOLATED DP2 BENCHMARK COMPLETE ===')
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == '__main__':
    main()

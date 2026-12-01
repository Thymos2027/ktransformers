"""Thermally-Guarded Orchestrator for 3A Formal MTP Acceptance on TaiShan.

Modes:
  - abba1 (default): off_a -> mtp1_a -> mtp1_b -> off_b
  - multistep:       mtp2_a -> mtp3_a (reusing same run_id & ref_outputs.json)

All stages fix TP2 / K64 / c96 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / max_total_tokens=73728 /
max_running_requests=4 / bs=[1,2,4] and ONLY toggle the speculative decoding flags.
"""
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


def start_container(name: str, mode: str, remote: str):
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
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_3a_formal.sh', mode)


def stop_container(name: str, run: Path, stage: str):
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
    (run / f'{stage}.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / f'{stage}.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def scp_to(local_path: Path, remote_dst: str):
    command(['scp', '-q', str(local_path), f'taishan:{remote_dst}'], timeout=60)


def scp_back(remote: str, rel: str, dst_path: Path):
    subprocess.run(
        ['scp', '-q', f'taishan:{remote}/{rel}', str(dst_path)],
        capture_output=True, text=True, timeout=60,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )


def run_stage(run_id: str, remote: str, run: Path, policy: SustainedTemperature, stage: str, mode: str, timeout_s=1800):
    cached = run / f'{stage}-summary.json'
    if cached.is_file():
        old = json.loads(cached.read_text(encoding='utf-8'))
        if old.get('passed'):
            print(f'=== Skipping already-passed stage {stage} (checkpoint resume) ===', flush=True)
            return old

    name = f'{run_id}-{stage}'
    write_json(run / 'status.json', dict(phase='running', current_stage=stage, mode=mode, run_id=run_id))
    print(f'=== Starting stage {stage} (mode={mode}) ===', flush=True)
    stop_container(name, run, stage)
    wait_idle(run, policy)
    start_container(name, mode, remote)

    bench_proc = subprocess.Popen(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan',
         shlex.join(['python3', f'{remote}/bench_3a_formal.py', remote, stage])],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    deadline = time.monotonic() + timeout_s
    bench_rc = None
    container_died = False
    try:
        while time.monotonic() < deadline:
            telemetry(run, policy)
            st = container_state(name)
            if not st['Running']:
                container_died = True
                print(f'[{stage}] Container exited early with code {st.get("ExitCode")}', flush=True)
                break
            rc = bench_proc.poll()
            if rc is not None:
                bench_rc = rc
                break
            time.sleep(3)
        else:
            raise TimeoutError(f'{stage} exceeded {timeout_s}s')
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
        (run / f'{stage}-bench.log').write_text(out or '', encoding='utf-8')
        stop_container(name, run, stage)
        wait_idle(run, policy)

    scp_back(remote, f'{stage}-summary.json', run / f'{stage}-summary.json')
    scp_back(remote, f'{stage}-outputs.json', run / f'{stage}-outputs.json')
    scp_back(remote, 'div_positions.json', run / 'div_positions.json')
    if (run / f'{stage}-summary.json').is_file():
        return json.loads((run / f'{stage}-summary.json').read_text(encoding='utf-8'))
    return dict(passed=False, stage=stage, bench_rc=bench_rc, container_died=container_died)


def main():
    suite = sys.argv[1] if len(sys.argv) > 1 else 'abba1'
    run_id = sys.argv[2] if len(sys.argv) > 2 else (
        'mtp3a-formal-' + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    )
    if suite == 'abba1':
        stages = [('off_a', 'off'), ('mtp1_a', 'mtp1'), ('mtp1_b', 'mtp1'), ('off_b', 'off')]
    elif suite == 'multistep':
        stages = [('mtp1_w', 'mtp1'), ('mtp2_a', 'mtp2'), ('mtp3_a', 'mtp3')]
    else:
        raise ValueError(f'Unknown suite: {suite}')

    remote = f'/data/deploy/{run_id}'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    policy = SustainedTemperature()

    print(f'=== 3A Formal MTP Acceptance: run_id={run_id} suite={suite} ===', flush=True)
    orig_st = container_state(ORIGINAL)
    if orig_st['Running']:
        raise RuntimeError(f'Original container {ORIGINAL} must remain stopped')
    wait_idle(run, policy)

    ssh('mkdir', '-p', remote, f'{remote}/logs')
    for fname in ('prepare_3a_sglang.py', 'bench_3a_formal.py', 'launch_3a_formal.sh'):
        scp_to(HERE / fname, f'{remote}/{fname}')
    ssh('bash', '-lc', f"sed -i 's/\\r$//' {remote}/launch_3a_formal.sh && chmod +x {remote}/launch_3a_formal.sh")

    ssh('bash', '-lc', f"""
set -e
if [ ! -d {remote}/mxfp4-kernel-tp2 ]; then cp -a {STEP0B_REF}/mxfp4-kernel {remote}/mxfp4-kernel-tp2; fi
if [ ! -d {remote}/sglang_3a ]; then python3 {remote}/prepare_3a_sglang.py {TP2_REF}/sglang {remote}/sglang_3a {remote}/patch-manifest.json; fi
""", timeout=180)
    scp_back(remote, 'patch-manifest.json', run / 'patch-manifest.json')

    results = {}
    for stage, mode in stages:
        res = run_stage(run_id, remote, run, policy, stage, mode)
        results[stage] = dict(passed=bool(res.get('passed')), mode=mode)
        if not res.get('passed'):
            print(f'!!! Stage {stage} FAILED; stopping suite early !!!', flush=True)
            break

    final_s = wait_idle(run, policy)
    summary = dict(
        run_id=run_id,
        suite=suite,
        completed_at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        all_passed=all(v['passed'] for v in results.values()) and len(results) == len(stages),
        results=results,
        cleanup_verified=True,
        final_cards=final_s['cards'],
        final_fans=final_s['fans'],
    )
    write_json(run / f'final-{suite}.json', summary)
    write_json(run / 'status.json', dict(phase='completed', suite=suite, run_id=run_id, all_passed=summary['all_passed']))
    print('=== 3A Formal MTP Acceptance COMPLETED ===', flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

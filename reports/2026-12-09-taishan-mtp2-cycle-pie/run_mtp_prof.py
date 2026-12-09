"""Thermally-guarded orchestrator for MTP2 Full-Cycle Pie Chart."""
import datetime as dt
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
STEP1_DIR = HERE.parent / '2026-12-01-taishan-tp2-c96-finalization'
MTP3A_DIR = HERE.parent / '2026-12-01-taishan-3a-mtp-acceptance'
SHARED_DIR = HERE.parent / '2026-12-09-taishan-shared-overlap'
sys.path.insert(0, str(HERE.parent / '2026-11-27-taishan-residency-ablation'))
from telemetry_policy import direct_sample
from thermal_policy import SustainedTemperature

FULLSTACK_REF = '/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final'
STEP0B_REF = '/data/deploy/dual-tp2-20261130-step0b-v1'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'


def now_run_id():
    tz = dt.timezone(dt.timedelta(hours=8))
    return 'mtp2-cycle-pie-' + dt.datetime.now(tz).strftime('%Y%m%d-%H%M%S')


def command(args, timeout=90):
    result = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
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
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_mtp_prof.sh')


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
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    (run / 'container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / 'container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else now_run_id()
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    remote = f'/data/deploy/{run_id}'
    name = f'{run_id}-prof'
    policy = SustainedTemperature()

    try:
        wait_idle(run, policy)
        print(f'[{run_id}] Both NPUs (2 & 5) idle. Preparing remote {remote}...', flush=True)
        ssh(
            'bash', '-c',
            f'mkdir -p {remote}/logs {remote}/mxfp4-kernel {remote}/prof_out && '
            f'if [ ! -d {remote}/sglang_base ]; then cp -a {FULLSTACK_REF}/sglang {remote}/sglang_base; fi && '
            f'cp -a {STEP0B_REF}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/ && '
            f'cp -a {STEP0B_REF}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/ && '
            f'chmod +x {remote}/mxfp4-kernel/*.so',
            timeout=120,
        )
        step1_files = ['prepare_tp2_sglang.py', 'kt_prefill_opt.py', 'mxfp4_fused_fast.cpp', 'kt_host_copy.cpp']
        command(
            ['scp', '-q',
             *[str(STEP1_DIR / f) for f in step1_files],
             str(MTP3A_DIR / 'prepare_3a_sglang.py'),
             str(SHARED_DIR / 'prepare_shared_overlap_sglang.py'),
             str(HERE / 'prepare_mtp_prof_sglang.py'),
             str(HERE / 'launch_mtp_prof.sh'),
             str(HERE / 'bench_mtp_prof.py'),
             f'taishan:{remote}/'],
            timeout=90,
        )
        ssh(
            'bash', '-c',
            f'sed -i "s/\\r$//" {remote}/launch_mtp_prof.sh && chmod +x {remote}/launch_mtp_prof.sh && '
            f'python3 {remote}/prepare_tp2_sglang.py {remote}/sglang_base {remote} && '
            f'python3 {remote}/prepare_3a_sglang.py {remote}/sglang_base {remote}/sglang {remote}/mtp3a-manifest.json && '
            f'python3 {remote}/prepare_shared_overlap_sglang.py {remote}/sglang && '
            f'python3 {remote}/prepare_mtp_prof_sglang.py {remote}/sglang && '
            f'touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so',
            timeout=120,
        )
        print(f'[{run_id}] Remote patched OK. Launching TP2 MTP2 profiler container...', flush=True)

        stop_container(name, run)
        wait_idle(run, policy)
        start_container(name, remote)

        remote_log = f'{remote}/bench_mtp_prof.log'
        pid = ssh(
            'bash', '-c',
            f'nohup python3 {remote}/bench_mtp_prof.py {remote} > {remote_log} 2>&1 < /dev/null & echo $!',
        ).strip()
        print(f'[{run_id}] Remote bench_mtp_prof.py pid={pid}', flush=True)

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

        # Make root-owned prof_out readable and tar pull CSVs + b1_1k rank0 trace
        ssh('bash', '-c', f'sudo -n chmod -R a+rX {remote}/prof_out {remote}/mtp_prof_rank*.jsonl 2>/dev/null || true')
        for fname in ('bench_mtp_prof.log', 'mtp-prof-progress.json', 'mtp_prof_rank0.jsonl', 'mtp_prof_rank1.jsonl'):
            subprocess.run(['scp', '-q', f'taishan:{remote}/{fname}', str(run / fname)],
                           capture_output=True, text=True, timeout=60,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

        tar_path = run / 'prof_out.tar.gz'
        ssh('bash', '-c',
            f'cd {remote}/prof_out && tar czf /tmp/{run_id}.tar.gz '
            f'*/rank*/*/ASCEND_PROFILER_OUTPUT/*.csv '
            f'*/rank*/*/ASCEND_PROFILER_OUTPUT/communication.json '
            f'b1_1k/rank0/*/ASCEND_PROFILER_OUTPUT/trace_view.json 2>/dev/null || true',
            timeout=120)
        subprocess.run(['scp', '-q', f'taishan:/tmp/{run_id}.tar.gz', str(tar_path)],
                       capture_output=True, text=True, timeout=120,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        ssh('bash', '-c', f'rm -f /tmp/{run_id}.tar.gz')
        if tar_path.is_file() and tar_path.stat().st_size > 100:
            (run / 'prof_out').mkdir(exist_ok=True)
            subprocess.run(['tar', '-xzf', str(tar_path), '-C', str(run / 'prof_out')], check=True)
            tar_path.unlink(missing_ok=True)

        wait_idle(run, policy)
        if failed_err:
            raise RuntimeError(failed_err)
        write_json(run / 'status.json', dict(phase='complete', run_id=run_id, cleanup_verified=True))
        print(f'=== {run_id} COMPLETE ===', flush=True)
    except Exception as exc:
        write_json(run / 'status.json', dict(phase='failed', error=f'{type(exc).__name__}: {exc}', run_id=run_id))
        try:
            stop_container(name, run)
            wait_idle(run, policy)
        except Exception:
            pass
        raise


if __name__ == '__main__':
    main()

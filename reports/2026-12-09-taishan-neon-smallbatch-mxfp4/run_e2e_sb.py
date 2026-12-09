"""Thermally-guarded E2E A/B orchestrator for ARM64 NEON Small-Batch MXFP4 on MTP2 & MTP3.

Usage:
  python run_e2e_sb.py <remote_kt_sb_dir>
Example:
  python run_e2e_sb.py /data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb
"""
import datetime as dt
import json
from pathlib import Path
import re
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
PHASES = ['mtp2_opt', 'mtp2_base', 'mtp3_opt']


def now_run_id():
    tz = dt.timezone(dt.timedelta(hours=8))
    return 'neon-sb-e2e-' + dt.datetime.now(tz).strftime('%Y%m%d-%H%M%S')


def command(args, timeout=60):
    result = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed ({result.returncode}): {result.stderr.strip()}')
    return result.stdout.strip()


def ssh(*args, timeout=60):
    return command(['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                    'taishan', shlex.join(args)], timeout)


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


def start_container(name: str, phase: str, remote: str, kt_sb_dir: str):
    kt_py_host = (FULLSTACK_REF + '/kt-kernel-opt/python') if phase == 'mtp2_base' else (kt_sb_dir + '/python')
    args = [
        'run', '-d', '--init', '--name', name, '--restart', 'no', '--network', 'host',
        '--ipc', 'host', '--privileged', '--security-opt', 'seccomp=unconfined',
        '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864',
        '--volumes-from', ORIGINAL + ':ro',
        '-v', remote + ':/experiment:rw',
        '-v', kt_py_host + ':/opt/pypkg/kt_kernel:ro',
        '-w', '/experiment',
    ]
    for d in ('davinci2', 'davinci5', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_e2e_sb.sh', phase)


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
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan',
         shlex.join(['sudo', '-n', 'docker', 'logs', name])],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60,
        stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    (run / f'{phase}.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / f'{phase}.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def scp_back(remote: str, fname: str, dst_dir: Path):
    subprocess.run(
        ['scp', '-q', f'taishan:{remote}/{fname}', str(dst_dir / fname)],
        capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )


def run_phase(run_id: str, remote: str, run: Path, policy: SustainedTemperature, phase: str, kt_sb_dir: str):
    name = f'{run_id}-{phase}'
    print(f'=== Starting {phase} ===', flush=True)
    stop_container(name, run, phase)
    wait_idle(run, policy)
    start_container(name, phase, remote, kt_sb_dir)
    remote_log = f'{remote}/{phase}-bench.log'
    pid = ssh(
        'bash', '-c',
        f'nohup python3 {remote}/bench_e2e_sb.py {remote} {phase} > {remote_log} 2>&1 < /dev/null & echo $!',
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

    for fname in (f'{phase}-bench.log', f'{phase}-progress.json', f'{phase}-summary.json'):
        scp_back(remote, fname, run)
    wait_idle(run, policy)

    if failed_err:
        raise RuntimeError(failed_err)
    res = json.loads((run / f'{phase}-summary.json').read_text(encoding='utf-8'))
    print(f'[{phase}] DONE 1K={res["formal_1k"]["dec_tps"]} (s400={res["formal_1k"]["s400_tps"]}) '
          f'4K={res["formal_4k"]["dec_tps"]} B2_r1={res["formal_b2_r1"]["agg_dec_tps"]} '
          f'B4_r1={res["formal_b4_r1"]["agg_dec_tps"]}', flush=True)
    return res


def main():
    kt_sb_dir = sys.argv[1]
    run_id = sys.argv[2] if len(sys.argv) > 2 else now_run_id()
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    remote = f'/data/deploy/{run_id}'
    policy = SustainedTemperature()

    try:
        wait_idle(run, policy)
        print(f'[{run_id}] Both NPUs (2 & 5) idle. Preparing remote {remote} (kt_sb={kt_sb_dir})...', flush=True)
        ssh(
            'bash', '-c',
            f'mkdir -p {remote}/logs {remote}/mxfp4-kernel && '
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
             str(HERE / 'launch_e2e_sb.sh'),
             str(HERE / 'bench_e2e_sb.py'),
             f'taishan:{remote}/'],
            timeout=90,
        )
        ssh(
            'bash', '-c',
            f'sed -i "s/\\r$//" {remote}/launch_e2e_sb.sh && chmod +x {remote}/launch_e2e_sb.sh && '
            f'python3 {remote}/prepare_tp2_sglang.py {remote}/sglang_base {remote} && '
            f'python3 {remote}/prepare_3a_sglang.py {remote}/sglang_base {remote}/sglang {remote}/mtp3a-manifest.json && '
            f'python3 {remote}/prepare_shared_overlap_sglang.py {remote}/sglang && '
            f'touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so',
            timeout=120,
        )
        print(f'[{run_id}] Remote patched OK (TP2 + 3A MTP + Shared Overlap).', flush=True)

        results = {}
        for phase in PHASES:
            results[phase] = run_phase(run_id, remote, run, policy, phase, kt_sb_dir)

        b, o, m3 = results['mtp2_base'], results['mtp2_opt'], results['mtp3_opt']
        comp = dict(
            kt_sb_dir=kt_sb_dir,
            bit_exact_mtp2_1k=(o['formal_1k']['output_ids_sha256'] == b['formal_1k']['output_ids_sha256']),
            bit_exact_mtp2_4k=(o['formal_4k']['output_ids_sha256'] == b['formal_4k']['output_ids_sha256']),
            bit_exact_mtp3_1k=(m3['formal_1k']['output_ids_sha256'] == b['formal_1k']['output_ids_sha256']),
            bit_exact_mtp3_4k=(m3['formal_4k']['output_ids_sha256'] == b['formal_4k']['output_ids_sha256']),
            b1_1k=dict(
                base_tps=b['formal_1k']['dec_tps'], opt_tps=o['formal_1k']['dec_tps'], mtp3_tps=m3['formal_1k']['dec_tps'],
                base_s400=b['formal_1k']['s400_tps'], opt_s400=o['formal_1k']['s400_tps'], mtp3_s400=m3['formal_1k']['s400_tps'],
                base_tpot=b['formal_1k']['tpot_ms'], opt_tpot=o['formal_1k']['tpot_ms'], mtp3_tpot=m3['formal_1k']['tpot_ms'],
                acc_base=b['formal_1k']['accept_len'], acc_opt=o['formal_1k']['accept_len'], acc_mtp3=m3['formal_1k']['accept_len'],
            ),
            b1_4k=dict(
                base_tps=b['formal_4k']['dec_tps'], opt_tps=o['formal_4k']['dec_tps'], mtp3_tps=m3['formal_4k']['dec_tps'],
                base_s400=b['formal_4k']['s400_tps'], opt_s400=o['formal_4k']['s400_tps'], mtp3_s400=m3['formal_4k']['s400_tps'],
                base_tpot=b['formal_4k']['tpot_ms'], opt_tpot=o['formal_4k']['tpot_ms'], mtp3_tpot=m3['formal_4k']['tpot_ms'],
                acc_base=b['formal_4k']['accept_len'], acc_opt=o['formal_4k']['accept_len'], acc_mtp3=m3['formal_4k']['accept_len'],
            ),
            b2_r1=dict(
                base_agg=b['formal_b2_r1']['agg_dec_tps'], opt_agg=o['formal_b2_r1']['agg_dec_tps'], mtp3_agg=m3['formal_b2_r1']['agg_dec_tps'],
                base_e2e=b['formal_b2_r1']['e2e_tps'], opt_e2e=o['formal_b2_r1']['e2e_tps'], mtp3_e2e=m3['formal_b2_r1']['e2e_tps'],
                base_tpot=b['formal_b2_r1']['med_tpot_ms'], opt_tpot=o['formal_b2_r1']['med_tpot_ms'], mtp3_tpot=m3['formal_b2_r1']['med_tpot_ms'],
            ),
            b4_r1=dict(
                base_agg=b['formal_b4_r1']['agg_dec_tps'], opt_agg=o['formal_b4_r1']['agg_dec_tps'], mtp3_agg=m3['formal_b4_r1']['agg_dec_tps'],
                base_e2e=b['formal_b4_r1']['e2e_tps'], opt_e2e=o['formal_b4_r1']['e2e_tps'], mtp3_e2e=m3['formal_b4_r1']['e2e_tps'],
                base_tpot=b['formal_b4_r1']['med_tpot_ms'], opt_tpot=o['formal_b4_r1']['med_tpot_ms'], mtp3_tpot=m3['formal_b4_r1']['med_tpot_ms'],
            ),
        )
        write_json(run / 'comparison.json', comp)
        write_json(run / 'status.json', dict(phase='complete', passed=True, run_id=run_id, cleanup_verified=True))
        print('=== NEON SMALL-BATCH E2E A/B COMPLETE ===', flush=True)
        print(json.dumps(comp, indent=2, ensure_ascii=False), flush=True)
    except Exception as exc:
        write_json(run / 'status.json', dict(phase='failed', error=f'{type(exc).__name__}: {exc}', run_id=run_id))
        for phase in PHASES:
            try:
                stop_container(f'{run_id}-{phase}', run, phase)
            except Exception:
                pass
        try:
            wait_idle(run, policy)
        except Exception:
            pass
        raise


if __name__ == '__main__':
    main()

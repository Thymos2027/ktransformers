"""Thermally-guarded Single-Card (TP1) A/B Orchestrator for Pure AIV HcPre (`hc_pre_aiv` V3)."""
import csv
import datetime as dt
import json
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
TP1_PIE_DIR = HERE.parent / '2026-12-16-taishan-tp1-decode-pie'
sys.path.insert(0, str(HERE.parent / '2026-11-27-taishan-residency-ablation'))
from telemetry_policy import direct_sample
from thermal_policy import SustainedTemperature

UNIFIED_REF = '/data/deploy/unified-v1-20261210'
KT_SB_PY = '/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python'
GATE_SO = '/data/deploy/hcpre-aiv-gate-20261217/libhc_pre_aiv.so'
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
        alarm = f'Fan telemetry below 4500 RPM: {sample["fans"]}'
    with (run / 'thermal.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(sample) + '\n')
    if alarm:
        raise RuntimeError(alarm)
    return sample


def wait_idle_npu2(run: Path, policy: SustainedTemperature):
    for _ in range(25):
        s = telemetry(run, policy)
        if 'No running processes found in NPU 2' in s['npu_raw']:
            return s
        time.sleep(2)
    raise RuntimeError('NPU 2 must be idle')


def stop_container(name: str, run: Path, arm: str):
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
    (run / f'container_{arm}.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    docker('rm', '-f', name, timeout=30)


def scp_back(remote: str, relpath: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ['scp', '-q', f'taishan:{remote}/{relpath}', str(dst)],
        capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )


def run_arm(run: Path, remote: str, run_id: str, arm: str, policy: SustainedTemperature):
    name = f'{run_id}-{arm}'
    stop_container(name, run, arm)
    wait_idle_npu2(run, policy)
    ssh('bash', '-c', f'rm -f {remote}/prof_events_rank0.jsonl {remote}/prof_arm.json {remote}/ab_{arm}.json')

    args = [
        'run', '-d', '--init', '--name', name, '--restart', 'no', '--network', 'host',
        '--ipc', 'host', '--privileged', '--security-opt', 'seccomp=unconfined',
        '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864',
        '--volumes-from', ORIGINAL + ':ro',
        '-v', remote + ':/experiment:rw',
        '-v', KT_SB_PY + ':/opt/pypkg/kt_kernel:ro',
        '-w', '/experiment',
    ]
    for d in ('davinci2', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args.extend(['--device', '/dev/' + d])
    docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_ab.sh', arm)

    remote_log = f'{remote}/bench_{arm}.log'
    pid = ssh('bash', '-c', f'nohup python3 {remote}/bench_ab.py {remote} {arm} > {remote_log} 2>&1 < /dev/null & echo $!').strip()
    print(f'[{run_id}] arm={arm} launched pid={pid}', flush=True)

    deadline = time.monotonic() + 1800
    err = None
    try:
        while True:
            telemetry(run, policy)
            alive = ssh('bash', '-c', f'kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD').strip() == 'ALIVE'
            if not alive:
                break
            if not container_state(name)['Running']:
                err = f'Container {name} exited unexpectedly'
                break
            if time.monotonic() >= deadline:
                err = f'Arm {arm} timed out'
                break
            time.sleep(3)
    finally:
        ssh('bash', '-c', f'kill {pid} 2>/dev/null || true', timeout=15)
        stop_container(name, run, arm)

    ssh('bash', '-c', f'sudo -n chmod -R a+rX {remote}/prof_out 2>/dev/null || true', timeout=30)
    for fn in (f'bench_{arm}.log', f'ab_{arm}.json'):
        scp_back(remote, fn, run / fn)
    found = ssh('bash', '-c', f'find {remote}/prof_out/b1_1k_{arm} -type f -name kernel_details.csv 2>/dev/null || true', timeout=30)
    for line in found.splitlines():
        line = line.strip()
        if line.startswith(remote + '/'):
            scp_back(remote, line[len(remote) + 1:], run / 'prof_csv' / f'b1_1k_{arm}' / 'kernel_details.csv')

    wait_idle_npu2(run, policy)
    if err:
        raise RuntimeError(err)


def parse_hcpre_ms(kcsv: Path):
    if not kcsv.is_file():
        return None
    with kcsv.open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    hc = [r for r in rows if 'hcpre' in (r.get('Type', '') + r.get('Name', '')).lower() or 'hc_pre_aiv' in (r.get('Type', '') + r.get('Name', '')).lower()]
    if not hc:
        return None
    steps = max(1, round(len(hc) / 86))
    tot_ms = sum(float(r['Duration(us)'] or 0) for r in hc) / 1000.0 / steps
    avg_us = sum(float(r['Duration(us)'] or 0) for r in hc) / len(hc)
    return dict(calls_per_step=round(len(hc) / steps, 1), ms_per_step=round(tot_ms, 3), avg_us=round(avg_us, 2), core=hc[0]['Accelerator Core'])


def main():
    tz = dt.timezone(dt.timedelta(hours=8))
    run_id = sys.argv[1] if len(sys.argv) > 1 else ('tp1-hcpre-ab-' + dt.datetime.now(tz).strftime('%Y%m%d-%H%M%S'))
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    remote = f'/data/deploy/{run_id}'
    policy = SustainedTemperature()

    try:
        wait_idle_npu2(run, policy)
        ssh(
            'bash', '-c',
            f'mkdir -p {remote}/logs {remote}/mxfp4-kernel {remote}/prof_out && '
            f'if [ ! -d {remote}/sglang ]; then cp -a {UNIFIED_REF}/sglang {remote}/sglang; fi && '
            f'cp -a {UNIFIED_REF}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/ && '
            f'cp -a {UNIFIED_REF}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/ && '
            f'cp -a {GATE_SO} {remote}/libhc_pre_aiv.so && chmod +x {remote}/libhc_pre_aiv.so {remote}/mxfp4-kernel/*.so',
            timeout=120,
        )
        command(
            ['scp', '-q',
             str(TP1_PIE_DIR / 'prepare_tp1_prof_sglang.py'),
             str(HERE / 'kt_hcpre_aiv.py'),
             str(HERE / 'prepare_hcpre_sglang.py'),
             str(HERE / 'launch_ab.sh'),
             str(HERE / 'bench_ab.py'),
             f'taishan:{remote}/'],
            timeout=90,
        )
        ssh(
            'bash', '-c',
            f'sed -i "s/\\r$//" {remote}/launch_ab.sh && chmod +x {remote}/launch_ab.sh && '
            f'python3 {remote}/prepare_tp1_prof_sglang.py {remote}/sglang && '
            f'python3 {remote}/prepare_hcpre_sglang.py {remote}/sglang && '
            f'touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so',
            timeout=90,
        )
        print(f'[{run_id}] Patched OK. Running base then opt on NPU 2...', flush=True)

        run_arm(run, remote, run_id, 'base', policy)
        run_arm(run, remote, run_id, 'opt', policy)

        b = json.loads((run / 'ab_base.json').read_text(encoding='utf-8'))
        o = json.loads((run / 'ab_opt.json').read_text(encoding='utf-8'))
        summary = dict(
            run_id=run_id,
            base=b,
            opt=o,
            hcpre_kernel_base=parse_hcpre_ms(run / 'prof_csv' / 'b1_1k_base' / 'kernel_details.csv'),
            hcpre_kernel_opt=parse_hcpre_ms(run / 'prof_csv' / 'b1_1k_opt' / 'kernel_details.csv'),
            clean_dev_ms_base=round(statistics.median(b['prof_events'][0]['clean_dev_ms']), 3) if b.get('prof_events') else None,
            clean_dev_ms_opt=round(statistics.median(o['prof_events'][0]['clean_dev_ms']), 3) if o.get('prof_events') else None,
        )
        write_json(run / 'ab-summary.json', summary)
        write_json(run / 'status.json', dict(phase='complete', run_id=run_id, cleanup_verified=True))
        print('=== AB COMPLETE ===')
        print(json.dumps({
            'clean_dev_ms': (summary['clean_dev_ms_base'], summary['clean_dev_ms_opt']),
            'hcpre_kernel': (summary['hcpre_kernel_base'], summary['hcpre_kernel_opt']),
            '1k_r1_tpot': (b['b1_1k_r1']['tpot_ms'], o['b1_1k_r1']['tpot_ms']),
            '1k_r1_tps': (b['b1_1k_r1']['decode_tps'], o['b1_1k_r1']['decode_tps']),
            '4k_tpot': (b['b1_4k']['tpot_ms'], o['b1_4k']['tpot_ms']),
            '4k_tps': (b['b1_4k']['decode_tps'], o['b1_4k']['decode_tps']),
            'func_ok': (b['func_math'], b['func_sort'], o['func_math'], o['func_sort']),
        }, indent=2), flush=True)
    except Exception as exc:
        write_json(run / 'status.json', dict(phase='failed', error=f'{type(exc).__name__}: {exc}', run_id=run_id))
        raise


if __name__ == '__main__':
    main()

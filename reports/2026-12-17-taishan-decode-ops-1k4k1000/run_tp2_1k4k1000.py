"""Thermally-guarded Dual-Card (TP2 / K=32 + MTP2) Standard 1K/4K -> 1000 A/B Orchestrator."""
import datetime as dt
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
HCPRE_DIR = REPORTS / '2026-12-17-taishan-tp1-hcpre-aiv'
ROPE_DIR = REPORTS / '2026-12-17-taishan-tp1-rope-aiv'
W8A8_DIR = REPORTS / '2026-12-17-taishan-tp1-w8a8-gemv'
sys.path.insert(0, str(REPORTS / '2026-11-27-taishan-residency-ablation'))
from telemetry_policy import direct_sample
from thermal_policy import SustainedTemperature

PF5_REF = '/data/deploy/prefill-v5-20261210'
KT_SB_PY = '/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python'
HCPRE_SO = '/data/deploy/hcpre-aiv-gate-20261217/libhc_pre_aiv.so'
ROPE_TP2_SO = '/data/deploy/rope-aiv-gate-20261217/libfused_qnorm_rope_aiv_tp2.so'
W8A8_3ST_SO = '/data/deploy/w8a8-gemv-gate-20261217/libw8a8_nz_gemv_cube.so'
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


def wait_idle_both(run: Path, policy: SustainedTemperature):
    for _ in range(25):
        s = telemetry(run, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            return s
        time.sleep(2)
    raise RuntimeError('TaiShan NPU 2 and NPU 5 must both be idle before TP2 run')


def stop_container(name: str, run: Path, arm: str):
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
    wait_idle_both(run, policy)
    ssh('bash', '-c', f'rm -f {remote}/ab_{arm}.json')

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
    docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_tp2_1k4k1000.sh', arm)

    remote_log = f'{remote}/bench_{arm}.log'
    pid = ssh('bash', '-c', f'nohup python3 {remote}/bench_1k4k1000.py {remote} {arm} > {remote_log} 2>&1 < /dev/null & echo $!').strip()
    print(f'[{run_id}] arm={arm} launched pid={pid}', flush=True)

    deadline = time.monotonic() + 2400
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

    for fn in (f'bench_{arm}.log', f'ab_{arm}.json'):
        scp_back(remote, fn, run / fn)
    wait_idle_both(run, policy)
    if err:
        raise RuntimeError(err)


def main():
    tz = dt.timezone(dt.timedelta(hours=8))
    run_id = sys.argv[1] if len(sys.argv) > 1 else ('tp2-k32-mtp2-1k4k1000-' + dt.datetime.now(tz).strftime('%Y%m%d-%H%M%S'))
    arms = sys.argv[2].split(',') if len(sys.argv) > 2 else ['base', 'stack123_3st']
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    remote = f'/data/deploy/{run_id}'
    policy = SustainedTemperature()

    try:
        wait_idle_both(run, policy)
        slot = lambda s: {'candidate_steps': [int(s)], 'up_hysteresis': 0.0, 'down_hysteresis': 0.0, 'ceiling_coeff': 0}
        adaptive_cfg = {'1': slot(2), '2': slot(2), '3': slot(2), '4': slot(2), '8': slot(0)}
        write_json(run / 'adaptive_cfg.json', adaptive_cfg)

        ssh(
            'bash', '-c',
            f'mkdir -p {remote}/logs {remote}/mxfp4-kernel && '
            f'if [ ! -d {remote}/sglang ]; then cp -a {PF5_REF}/sglang {remote}/sglang; fi && '
            f'cp -af {PF5_REF}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/ && '
            f'cp -af {PF5_REF}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/ && '
            f'cp -af {HCPRE_SO} {remote}/libhc_pre_aiv.so && '
            f'cp -af {ROPE_TP2_SO} {remote}/libfused_qnorm_rope_aiv_tp2.so && '
            f'cp -af {W8A8_3ST_SO} {remote}/libw8a8_nz_gemv_cube.so && '
            f'chmod +x {remote}/*.so {remote}/mxfp4-kernel/*.so',
            timeout=180,
        )
        command(
            ['scp', '-q',
             str(HCPRE_DIR / 'kt_hcpre_aiv.py'),
             str(HCPRE_DIR / 'prepare_hcpre_sglang.py'),
             str(ROPE_DIR / 'prepare_rope_sglang.py'),
             str(HERE / 'prepare_rope_sglang_tp2.py'),
             str(HERE / 'kt_rope_aiv.py'),
             str(W8A8_DIR / 'kt_w8a8_gemv.py'),
             str(W8A8_DIR / 'prepare_w8a8_sglang.py'),
             str(HERE / 'bench_1k4k1000.py'),
             str(HERE / 'launch_tp2_1k4k1000.sh'),
             str(run / 'adaptive_cfg.json'),
             f'taishan:{remote}/'],
            timeout=90,
        )
        ssh(
            'bash', '-c',
            f'sed -i "s/\\r$//" {remote}/launch_tp2_1k4k1000.sh && chmod +x {remote}/launch_tp2_1k4k1000.sh && '
            f'python3 {remote}/prepare_hcpre_sglang.py {remote}/sglang && '
            f'python3 {remote}/prepare_rope_sglang_tp2.py {remote}/sglang && '
            f'python3 {remote}/prepare_w8a8_sglang.py {remote}/sglang && '
            f'touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so',
            timeout=90,
        )
        print(f'[{run_id}] Patched OK. Running arms={arms} on NPU 2+5 (TP2 K=32 + MTP2)...', flush=True)

        results = {}
        for arm in arms:
            run_arm(run, remote, run_id, arm, policy)
            results[arm] = json.loads((run / f'ab_{arm}.json').read_text(encoding='utf-8'))

        summary = dict(run_id=run_id, arms=arms, results=results)
        write_json(run / 'ab-summary.json', summary)
        write_json(run / 'status.json', dict(phase='complete', run_id=run_id, cleanup_verified=True))
        print('=== TP2 K32 MTP2 1K/4K->1000 AB COMPLETE ===')
        for arm in arms:
            d = results[arm]
            print(
                f'  [{arm:12s}] 1k_r1={d["b1_1k_r1"]["tpot_ms"]}ms ({d["b1_1k_r1"]["decode_tps"]} tps, s400={d["b1_1k_r1"]["s400_tps"]}, sha={d["b1_1k_r1"]["out_sha"]}) | '
                f'4k_r0={d["b1_4k_r0"]["tpot_ms"]}ms ({d["b1_4k_r0"]["decode_tps"]} tps, s400={d["b1_4k_r0"]["s400_tps"]}, sha={d["b1_4k_r0"]["out_sha"]}) | '
                f'func=({d["func_math"]},{d["func_sort"]})',
                flush=True,
            )
    except Exception as exc:
        write_json(run / 'status.json', dict(phase='failed', error=f'{type(exc).__name__}: {exc}', run_id=run_id))
        raise


if __name__ == '__main__':
    main()

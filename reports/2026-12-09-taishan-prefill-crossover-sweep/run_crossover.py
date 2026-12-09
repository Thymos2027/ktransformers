"""Thermally-guarded orchestrator for Prefill Crossover Sweep (TP2 / K64 / 96t):
  - Temporarily stops qwen36-coding-offload, runs Container A (hybrid_cpu) and Container B (forced_stream),
    then automatically restarts qwen36-coding-offload.
  - Reuses finalized TP2/K64/96t artifacts from 2026-12-01-taishan-tp2-c96-finalization.
"""
import datetime as dt
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
STEP1_DIR = HERE.parent / '2026-12-01-taishan-tp2-c96-finalization'
sys.path.insert(0, str(HERE.parent / '2026-11-27-taishan-residency-ablation'))
from telemetry_policy import direct_sample
from thermal_policy import SustainedTemperature

FULLSTACK_REF = '/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final'
STEP0B_REF = '/data/deploy/dual-tp2-20261130-step0b-v1'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'
PAUSE_CONTAINER = 'qwen36-coding-offload'

PHASES = ['hybrid_cpu', 'forced_stream']


def now_run_id():
    tz = dt.timezone(dt.timedelta(hours=8))
    return 'prefill-crossover-' + dt.datetime.now(tz).strftime('%Y%m%d-%H%M%S')


def command(args, timeout=45):
    result = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed ({result.returncode}): {result.stderr.strip()}')
    return result.stdout.strip()


def ssh(*args, timeout=45):
    return command(['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                    'taishan', shlex.join(args)], timeout)


def docker(*args, timeout=45):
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
    for d in ('davinci2', 'davinci5', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch.sh', phase)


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
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    (run / f'{phase}.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / f'{phase}.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def scp_back(remote: str, fname: str, dst_dir: Path):
    subprocess.run(
        ['scp', '-q', f'taishan:{remote}/{fname}', str(dst_dir / fname)],
        capture_output=True, text=True, timeout=60,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )


def ols_fit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    return dict(intercept_s=round(intercept, 4), slope_ms_per_tok=round(slope * 1000.0, 4), r2=round(r2, 5))


def analyze(results: dict):
    cpu_sw = results['hybrid_cpu']['sweep']
    str_sw = results['forced_stream']['sweep']

    table = []
    for m in [256, 512, 768, 1024, 1536, 4096]:
        k = str(m)
        c = cpu_sw.get(k)
        s = str_sw.get(k)
        c_warm = c['warm_ttft_mean_s'] if c else None
        s_warm = s['warm_ttft_mean_s'] if s else None
        speedup = round(c_warm / s_warm, 3) if (c_warm and s_warm) else None
        delta_s = round(c_warm - s_warm, 4) if (c_warm is not None and s_warm is not None) else None
        table.append(dict(
            M=m,
            cpu_cold_s=c['cold_ttft_s'] if c else None,
            cpu_warm_s=c['warm_ttft_s'] if c else None,
            cpu_warm_mean_s=c_warm,
            stream_cold_s=s['cold_ttft_s'] if s else None,
            stream_warm_s=s['warm_ttft_s'] if s else None,
            stream_warm_mean_s=s_warm,
            cpu_minus_stream_s=delta_s,
            stream_speedup_x=speedup,
        ))

    cpu_xs = [row['M'] for row in table if row['cpu_warm_mean_s'] is not None]
    cpu_ys = [row['cpu_warm_mean_s'] for row in table if row['cpu_warm_mean_s'] is not None]
    str_xs = [row['M'] for row in table if row['stream_warm_mean_s'] is not None]
    str_ys = [row['stream_warm_mean_s'] for row in table if row['stream_warm_mean_s'] is not None]

    cpu_fit = ols_fit(cpu_xs, cpu_ys)
    str_fit = ols_fit(str_xs, str_ys)
    # Also fit stream on <=1536 for local crossover accuracy
    str_xs_short = [row['M'] for row in table if row['M'] <= 1536 and row['stream_warm_mean_s'] is not None]
    str_ys_short = [row['stream_warm_mean_s'] for row in table if row['M'] <= 1536 and row['stream_warm_mean_s'] is not None]
    str_fit_short = ols_fit(str_xs_short, str_ys_short)

    denom = (cpu_fit['slope_ms_per_tok'] - str_fit['slope_ms_per_tok']) / 1000.0
    m_star_all = round((str_fit['intercept_s'] - cpu_fit['intercept_s']) / denom, 1) if abs(denom) > 1e-9 else None
    denom_s = (cpu_fit['slope_ms_per_tok'] - str_fit_short['slope_ms_per_tok']) / 1000.0
    m_star_short = round((str_fit_short['intercept_s'] - cpu_fit['intercept_s']) / denom_s, 1) if abs(denom_s) > 1e-9 else None

    return dict(
        table=table,
        cpu_linear_fit=cpu_fit,
        stream_linear_fit_all=str_fit,
        stream_linear_fit_le1536=str_fit_short,
        crossover_m_all=m_star_all,
        crossover_m_le1536=m_star_short,
    )


def run_phase(run_id: str, remote: str, run: Path, policy: SustainedTemperature, phase: str):
    cached = run / f'{phase}-summary.json'
    if cached.is_file():
        old = json.loads(cached.read_text(encoding='utf-8'))
        if old.get('passed'):
            print(f'=== Skipping already-passed phase {phase} (checkpoint resume) ===', flush=True)
            return old

    name = f'{run_id}-{phase}'
    write_json(run / 'status.json', dict(phase='running', current_phase=phase, run_id=run_id))
    print(f'=== Starting {phase} ===', flush=True)
    stop_container(name, run, phase)
    wait_idle(run, policy)
    start_container(name, phase, remote)
    remote_log = f'{remote}/{phase}-bench.log'
    pid = ssh(
        'bash', '-c',
        f'nohup python3 {remote}/bench_crossover.py {remote} {name} {phase} '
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

    for suffix in (f'{phase}-bench.log', f'{phase}-progress.json', f'{phase}-summary.json'):
        scp_back(remote, suffix, run)
    wait_idle(run, policy)

    if failed_err:
        raise RuntimeError(failed_err)
    prog_file = run / f'{phase}-progress.json'
    prog = json.loads(prog_file.read_text(encoding='utf-8')) if prog_file.is_file() else {}
    if prog.get('step') != 'complete':
        tail = (run / f'{phase}-bench.log').read_text(encoding='utf-8', errors='replace')[-1800:] if (run / f'{phase}-bench.log').is_file() else ''
        raise RuntimeError(f'Phase {phase} incomplete ({prog}):\n{tail}')
    res = json.loads((run / f'{phase}-summary.json').read_text(encoding='utf-8'))
    print(f'[{phase}] PASSED={res["passed"]}', flush=True)
    return res


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else now_run_id()
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    remote = f'/data/deploy/{run_id}'
    policy = SustainedTemperature()

    # Check whether PAUSE_CONTAINER was running (or should be restarted on resume)
    was_running = '--restart-qwen36' in sys.argv
    if not was_running:
        try:
            st = container_state(PAUSE_CONTAINER)
            was_running = bool(st.get('Running'))
        except Exception:
            was_running = False

    if was_running:
        try:
            if container_state(PAUSE_CONTAINER).get('Running'):
                print(f'[{run_id}] Stopping {PAUSE_CONTAINER} cleanly before experiment...', flush=True)
                docker('stop', '--time', '30', PAUSE_CONTAINER, timeout=60)
        except Exception:
            pass

    try:
        wait_idle(run, policy)
        print(f'[{run_id}] Both NPUs (2 & 5) verified idle. Preparing remote workspace {remote}...', flush=True)

        ssh(
            'bash', '-c',
            f'mkdir -p {remote}/logs {remote}/mxfp4-kernel && '
            f'if [ ! -d {remote}/sglang ]; then cp -a {FULLSTACK_REF}/sglang {remote}/sglang; fi && '
            f'cp -a {STEP0B_REF}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/ && '
            f'cp -a {STEP0B_REF}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/ && '
            f'chmod +x {remote}/mxfp4-kernel/*.so',
            timeout=120,
        )
        step1_files = ['prepare_tp2_sglang.py', 'kt_prefill_opt.py', 'mxfp4_fused_fast.cpp', 'kt_host_copy.cpp']
        local_files = ['launch.sh', 'bench_crossover.py']
        command(['scp', '-q', *[str(STEP1_DIR / f) for f in step1_files], *[str(HERE / f) for f in local_files], f'taishan:{remote}/'], timeout=90)
        ssh(
            'bash', '-c',
            f'sed -i "s/\\r$//" {remote}/launch.sh && chmod +x {remote}/launch.sh && '
            f'if [ ! -f {remote}/tp2-patch-manifest.json ]; then python3 {remote}/prepare_tp2_sglang.py {remote}/sglang {remote}; fi && '
            f'touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so',
            timeout=60,
        )
        print(f'[{run_id}] Remote workspace prepared OK', flush=True)

        results = {}
        for phase in PHASES:
            results[phase] = run_phase(run_id, remote, run, policy, phase)

        analysis = analyze(results)
        write_json(run / 'summary.json', dict(
            passed=True,
            run_id=run_id,
            analysis=analysis,
            results=results,
        ))
        write_json(run / 'status.json', dict(
            phase='complete',
            passed=True,
            run_id=run_id,
            remote=remote,
            qwen36_restarted=was_running,
        ))
        print('=== PREFILL CROSSOVER SWEEP COMPLETE ===', flush=True)
        print(json.dumps(analysis, indent=2, ensure_ascii=False), flush=True)
    except Exception as exc:
        write_json(run / 'status.json', dict(
            phase='failed',
            error=f'{type(exc).__name__}: {exc}',
            run_id=run_id,
            remote=remote,
        ))
        raise
    finally:
        for phase in PHASES:
            try:
                stop_container(f'{run_id}-{phase}', run, phase)
            except Exception:
                pass
        try:
            wait_idle(run, policy)
        except Exception:
            pass
        if was_running:
            print(f'[{run_id}] Restarting {PAUSE_CONTAINER}...', flush=True)
            try:
                docker('start', PAUSE_CONTAINER, timeout=60)
                print(f'[{run_id}] {PAUSE_CONTAINER} restarted OK', flush=True)
            except Exception as e:
                print(f'[{run_id}] WARNING: failed to restart {PAUSE_CONTAINER}: {e}', flush=True)


if __name__ == '__main__':
    main()

"""Local Thermally-Guarded Orchestrator for Step 3 Probes (3A + 3B + 2C) on TaiShan.

Executes sequentially under 3-second NPU thermal (<90C/10s) and fan (>=4500 RPM x4) guard:
  1. Preflight: SSH check, NPU 2 & NPU 5 idle check, original container stopped check,
     isolated SGLang tree copies + prepare_step3_sglang.py patching for 3A, 3B, 2C.
  2. Probe 3A (container 'probe_3a', optional fallback 'probe_3a_eager'):
     Native mtp.0 (NEXTN) speculative decoding minimal feasibility gate.
  3. Probe 3B (containers 'probe_3b_gate' + 'probe_3b_e2e'):
     EP2 32K Prefill local compact routing Stage 0 single-layer gate + E2E ABBA.
  4. Probe 2C (container 'probe_2c'):
     TP2 Decode non-CPU fine-grained timing & upstream sglang #40673 assessment.
  5. Cleanup & Postflight: container removal, artifact retrieval, NPU 2 & NPU 5 idle verification.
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
EP2_REF = '/data/deploy/dual-ep2-20261130-v3'
STEP0B_REF = '/data/deploy/dual-tp2-20261130-step0b-v1'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'


def command(args, timeout=90):
    result = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed ({result.returncode}): {result.stderr.strip()}')
    return result.stdout.strip()


def ssh(*args, timeout=90):
    return command(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'taishan', shlex.join(args)],
        timeout,
    )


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
    for _ in range(18):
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
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_step3.sh', phase)


def stop_container(name: str, run: Path, phase: str):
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


def run_server_phase(run_id: str, remote: str, run: Path, policy: SustainedTemperature, phase: str, bench_cmd: list, timeout_s: int = 1200):
    name = f'{run_id}-{phase}'
    write_json(run / 'status.json', dict(phase='running', current_phase=phase, run_id=run_id))
    print(f'=== Starting {phase} ===', flush=True)
    stop_container(name, run, phase)
    wait_idle(run, policy)
    start_container(name, phase, remote)

    # Launch remote benchmark client in background while local orchestrator monitors thermal + container liveness
    bench_log_remote = f'{remote}/{phase}-bench.log'
    bench_proc = subprocess.Popen(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan', shlex.join(bench_cmd)],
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
                print(f'[{phase}] Container exited early with code {st.get("ExitCode")}', flush=True)
                break
            rc = bench_proc.poll()
            if rc is not None:
                bench_rc = rc
                break
            time.sleep(3)
        else:
            raise TimeoutError(f'{phase} exceeded {timeout_s}s')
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
        (run / f'{phase}-bench.log').write_text(out or '', encoding='utf-8')
        stop_container(name, run, phase)
        wait_idle(run, policy)
    return dict(phase=phase, bench_rc=bench_rc, container_died=container_died)


def run_batch_phase(run_id: str, remote: str, run: Path, policy: SustainedTemperature, phase: str, timeout_s: int = 900):
    name = f'{run_id}-{phase}'
    write_json(run / 'status.json', dict(phase='running', current_phase=phase, run_id=run_id))
    print(f'=== Starting {phase} ===', flush=True)
    stop_container(name, run, phase)
    wait_idle(run, policy)
    start_container(name, phase, remote)
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            telemetry(run, policy)
            st = container_state(name)
            if not st['Running']:
                rc = st.get('ExitCode')
                print(f'[{phase}] Container finished with ExitCode={rc}', flush=True)
                return dict(phase=phase, exit_code=rc)
            time.sleep(3)
        raise TimeoutError(f'{phase} exceeded {timeout_s}s')
    finally:
        stop_container(name, run, phase)
        wait_idle(run, policy)


def main():
    phases_arg = sys.argv[1] if len(sys.argv) > 1 else 'all'
    run_id = sys.argv[2] if len(sys.argv) > 2 else (
        'step3-probes-' + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    )
    want = set(phases_arg.split(',')) if phases_arg != 'all' else {'3a', '3b', '2c'}
    remote = f'/data/deploy/{run_id}'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    policy = SustainedTemperature()

    print(f'=== Step 3 Orchestrator: run_id={run_id} phases={sorted(want)} ===', flush=True)
    write_json(run / 'status.json', dict(phase='preflight', run_id=run_id, want=sorted(want)))

    # 1. Preflight checks
    orig_st = container_state(ORIGINAL)
    if orig_st['Running']:
        raise RuntimeError(f'Original container {ORIGINAL} must remain stopped')
    wait_idle(run, policy)

    ssh('mkdir', '-p', remote, f'{remote}/logs')
    for fname in ('prepare_step3_sglang.py', 'probe_3b_gate.py', 'probe_3a_bench.py', 'probe_3b_e2e.py', 'probe_2c_bench.py', 'launch_step3.sh'):
        scp_to(HERE / fname, f'{remote}/{fname}')
    ssh('bash', '-lc', f"sed -i 's/\\r$//' {remote}/launch_step3.sh && chmod +x {remote}/launch_step3.sh")

    # Copy isolated SGLang trees & prebuilt kernels only for requested phases
    if '3a' in want:
        ssh('bash', '-lc', f"""
set -e
if [ ! -d {remote}/mxfp4-kernel-tp2 ]; then cp -a {STEP0B_REF}/mxfp4-kernel {remote}/mxfp4-kernel-tp2; fi
python3 {remote}/prepare_step3_sglang.py 3a {TP2_REF}/sglang {remote}/sglang_3a {remote}/patch-manifest-3a.json
""", timeout=180)
        scp_back(remote, 'patch-manifest-3a.json', run / 'patch-manifest-3a.json')

    if '3b' in want:
        ssh('bash', '-lc', f"""
set -e
if [ ! -d {remote}/mxfp4-kernel-ep2 ]; then cp -a {EP2_REF}/mxfp4-kernel {remote}/mxfp4-kernel-ep2; fi
python3 {remote}/prepare_step3_sglang.py 3b {EP2_REF}/sglang {remote}/sglang_3b {remote}/patch-manifest-3b.json
""", timeout=180)
        scp_back(remote, 'patch-manifest-3b.json', run / 'patch-manifest-3b.json')

    if '2c' in want:
        ssh('bash', '-lc', f"""
set -e
if [ ! -d {remote}/mxfp4-kernel-tp2 ]; then cp -a {STEP0B_REF}/mxfp4-kernel {remote}/mxfp4-kernel-tp2; fi
python3 {remote}/prepare_step3_sglang.py 2c {TP2_REF}/sglang {remote}/sglang_2c {remote}/patch-manifest-2c.json
""", timeout=180)
        scp_back(remote, 'patch-manifest-2c.json', run / 'patch-manifest-2c.json')

    results = {}

    # 2. Probe 3A: Native mtp.0 (NEXTN) feasibility gate
    if '3a' in want:
        r3a = run_server_phase(
            run_id, remote, run, policy, 'probe_3a',
            ['python3', f'{remote}/probe_3a_bench.py', remote],
            timeout_s=1200,
        )
        scp_back(remote, 'probe3a-summary.json', run / 'probe3a-graph-summary.json')
        r3a_ok = (run / 'probe3a-graph-summary.json').is_file()
        results['probe_3a_graph'] = r3a
        if not r3a_ok:
            print('=== Probe 3A graph mode did not complete; running Eager diagnostic fallback ===', flush=True)
            r3a_e = run_server_phase(
                run_id, remote, run, policy, 'probe_3a_eager',
                ['python3', f'{remote}/probe_3a_bench.py', remote],
                timeout_s=1200,
            )
            scp_back(remote, 'probe3a-summary.json', run / 'probe3a-eager-summary.json')
            results['probe_3a_eager'] = r3a_e

    # 3. Probe 3B: EP2 32K Prefill local compact routing
    if '3b' in want:
        r3bg = run_batch_phase(run_id, remote, run, policy, 'probe_3b_gate', timeout_s=900)
        scp_back(remote, 'probe3b-gate-summary.json', run / 'probe3b-gate-summary.json')
        results['probe_3b_gate'] = r3bg
        if (run / 'probe3b-gate-summary.json').is_file():
            gsum = json.loads((run / 'probe3b-gate-summary.json').read_text(encoding='utf-8'))
            best_mode = gsum.get('best_compact_mode')
            if best_mode:
                print(f'=== Probe 3B Stage 0 PASSED (best={best_mode}); running E2E 32K ABBA ===', flush=True)
                r3be = run_server_phase(
                    run_id, remote, run, policy, 'probe_3b_e2e',
                    ['python3', f'{remote}/probe_3b_e2e.py', remote],
                    timeout_s=1500,
                )
                scp_back(remote, 'probe3b-e2e-summary.json', run / 'probe3b-e2e-summary.json')
                results['probe_3b_e2e'] = r3be

    # 4. Probe 2C: TP2 Decode non-CPU fine-grained timing & #40673 assessment
    if '2c' in want:
        r2c = run_server_phase(
            run_id, remote, run, policy, 'probe_2c',
            ['python3', f'{remote}/probe_2c_bench.py', remote],
            timeout_s=1200,
        )
        scp_back(remote, 'probe2c-summary.json', run / 'probe2c-summary.json')
        scp_back(remote, 'decode_2c_rank0.jsonl', run / 'decode_2c_rank0.jsonl')
        scp_back(remote, 'decode_2c_rank1.jsonl', run / 'decode_2c_rank1.jsonl')
        results['probe_2c'] = r2c

    final_s = wait_idle(run, policy)
    final_summary = dict(
        run_id=run_id,
        completed_at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        results=results,
        cleanup_verified=True,
        final_cards=final_s['cards'],
        final_fans=final_s['fans'],
    )
    write_json(run / 'final-summary.json', final_summary)
    write_json(run / 'status.json', dict(phase='completed', run_id=run_id, results=results))
    print('=== Step 3 Orchestrator COMPLETED ===', flush=True)
    print(json.dumps(final_summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

"""Local guarded runner for Step 2b: 32K Capacity Gate + Same-Version TP2/K64 vs TP1/K28 Comparison."""
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-11-27-taishan-residency-ablation'))
from telemetry_policy import direct_sample, read_command
from thermal_policy import SustainedTemperature

FULLSTACK_REF = '/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final'
STEP0B_REF = '/data/deploy/dual-tp2-20261130-step0b-v1'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'
BMC_CHECK = 'ipmcget -d faninfo'

PHASE_CFG = {
    'tp2k64_32k': dict(tp=2, experts=64, cpuinfer=80),
    'tp1k28_32k': dict(tp=1, experts=28, cpuinfer=96),
}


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


def start_server_container(name: str, phase: str, remote: str, tp: int):
    args = [
        'run', '-d', '--init', '--name', name, '--restart', 'no', '--network', 'host',
        '--ipc', 'host', '--privileged', '--security-opt', 'seccomp=unconfined',
        '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864',
        '--volumes-from', ORIGINAL + ':ro',
        '-v', remote + ':/experiment:rw',
        '-v', FULLSTACK_REF + '/kt-kernel-opt/python:/opt/pypkg/kt_kernel:ro',
        '-w', '/experiment',
    ]
    devices = ['davinci2', 'davinci_manager', 'devmm_svm', 'hisi_hdc']
    if tp == 2:
        devices.insert(1, 'davinci5')
    for d in devices:
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch.sh', phase)


def stop_server_container(name: str, run: Path, phase: str):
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
    logs = ssh('bash', '-c', f'sudo -n docker logs {shlex.quote(name)} 2>&1', timeout=60)
    (run / f'{phase}.container.log').write_text(logs + '\n', encoding='utf-8')
    write_json(run / f'{phase}.container.json', state)
    if state['Running']:
        raise RuntimeError(f'{name} failed to stop')


def pull_phase_artifacts(run: Path, remote: str, phase: str):
    names = ssh('find', remote, '-maxdepth', '1', '-type', 'f', '-name', f'{phase}-*', '-printf', '%f\n')
    for fname in names.splitlines():
        if fname:
            command(['scp', '-q', '-o', 'BatchMode=yes', f'taishan:{remote}/{fname}', str(run / fname)], timeout=60)


def run_phase(run: Path, run_id: str, remote: str, phase: str, policy: SustainedTemperature, fan_mode: str):
    cfg = PHASE_CFG[phase]
    name = f'{run_id}-{phase}'
    status = run / 'status.json'
    assert_idle(telemetry(run, policy))
    container_id = start_server_container(name, phase, remote, cfg['tp'])
    write_json(status, dict(phase=phase, state='running', run_id=run_id, remote=remote,
                            container=name, container_id=container_id, initial_fan_mode=fan_mode))
    bench_proc = None
    try:
        bench_cmd = [
            'ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'taishan',
            shlex.join(['python3', '-u', f'{remote}/bench_client.py', remote, name, phase,
                        str(cfg['tp']), str(cfg['experts']), str(cfg['cpuinfer'])]),
        ]
        bench_log = (run / f'{phase}-bench.log').open('w', encoding='utf-8')
        bench_proc = subprocess.Popen(
            bench_cmd, stdout=bench_log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        deadline = time.monotonic() + 2700
        while True:
            telemetry(run, policy)
            rc = bench_proc.poll()
            if rc is not None:
                bench_log.close()
                if rc != 0:
                    raise RuntimeError(f'bench_client failed for {phase} (exit={rc}); see {phase}-bench.log')
                break
            if not container_state(name)['Running']:
                bench_proc.terminate()
                bench_log.close()
                raise RuntimeError(f'Server container {name} exited unexpectedly during {phase}')
            if time.monotonic() >= deadline:
                bench_proc.terminate()
                bench_log.close()
                raise RuntimeError(f'Phase {phase} exceeded 2700s budget')
            time.sleep(3)
    finally:
        if bench_proc is not None and bench_proc.poll() is None:
            bench_proc.terminate()
        stop_server_container(name, run, phase)
        pull_phase_artifacts(run, remote, phase)

    for _ in range(15):
        s = telemetry(run, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            break
        time.sleep(2)
    assert_idle(telemetry(run, policy))


def compare_tp2_vs_tp1(summaries: dict):
    s2 = summaries.get('tp2k64_32k')
    s1 = summaries.get('tp1k28_32k')
    if not (s2 and s1):
        return {}
    by2 = {r['tag']: r for r in s2['results']}
    by1 = {r['tag']: r for r in s1['results']}
    perf = {}
    for tag in ('cold_first_4k_64', 'warm_4k_64', 'long_16k_64', 'long_32k_64', 'long_32k_1000'):
        if tag in by2 and tag in by1:
            a, b = by2[tag], by1[tag]
            perf[tag] = dict(
                tp2_ttft_s=a['ttft_seconds'],
                tp1_ttft_s=b['ttft_seconds'],
                ttft_speedup=round(b['ttft_seconds'] / a['ttft_seconds'], 3),
                tp2_tpot_ms=a['tpot_ms'],
                tp1_tpot_ms=b['tpot_ms'],
                tp2_steady_400_tps=a['steady_400_end_tps'],
                tp1_steady_400_tps=b['steady_400_end_tps'],
                tp2_total_s=a['total_seconds'],
                tp1_total_s=b['total_seconds'],
                total_speedup=round(b['total_seconds'] / a['total_seconds'], 3),
            )

    # Cross-TP 4K fixed-history logprob comparison
    lp2 = s2.get('long_logprob_probe') or {}
    lp1 = s1.get('long_logprob_probe') or {}
    pos_cmp = []
    for p2, p1 in zip(lp2.get('positions', []), lp1.get('positions', [])):
        t2_ids = {x[1] for x in (p2.get('top5_logprobs') or [])}
        t1_ids = {x[1] for x in (p1.get('top5_logprobs') or [])}
        pos_cmp.append(dict(
            offset=p2['offset'],
            prompt_tokens=p2['prompt_tokens'],
            tp2_next_id=p2['next_token_id'],
            tp1_next_id=p1['next_token_id'],
            top1_match=(p2['next_token_id'] == p1['next_token_id']),
            top5_overlap=len(t2_ids & t1_ids),
            next_lp_diff=(
                round(abs(p2['next_token_logprob'] - p1['next_token_logprob']), 6)
                if (p2['next_token_id'] == p1['next_token_id']
                    and p2['next_token_logprob'] is not None
                    and p1['next_token_logprob'] is not None)
                else None
            ),
        ))
    return dict(
        performance_tp2k64_vs_tp1k28=perf,
        cross_tp_4k_fixed_history=pos_cmp,
    )


def main():
    if len(sys.argv) < 3:
        print('Usage: run_step2b.py <run_id> <phase1> [phase2 ...]', file=sys.stderr)
        return 2
    run_id = sys.argv[1]
    phases = sys.argv[2:]
    for p in phases:
        if p not in PHASE_CFG:
            raise ValueError(f'Unknown phase: {p}')

    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=False)
    remote = f'/data/deploy/{run_id}'
    status = run / 'status.json'
    policy = SustainedTemperature()
    write_json(status, dict(phase='preflight', run_id=run_id, remote=remote, phases=phases))

    try:
        fan_info, _, _ = read_command('taishan-ibmc', BMC_CHECK)
        match = re.search(r'Current mode:\s*(auto|manual)\b', fan_info, re.IGNORECASE)
        if not match:
            raise RuntimeError(f'Could not identify iBMC fan mode: {fan_info.strip()}')
        fan_mode = match[1].lower()
        (run / 'initial-fan-mode.txt').write_text(fan_info, encoding='utf-8')
        assert_idle(telemetry(run, policy))
        before = container_state(ORIGINAL)
        if before['Running']:
            raise RuntimeError(f'{ORIGINAL} is running')

        ssh('mkdir', '-p', remote, f'{remote}/mxfp4-kernel', f'{remote}/logs')
        ssh('cp', '-a', f'{FULLSTACK_REF}/sglang', f'{remote}/sglang', timeout=120)
        ssh('cp', '-a', f'{STEP0B_REF}/mxfp4-kernel/libmxfp4fast.so',
            f'{STEP0B_REF}/mxfp4-kernel/libkthostcopy.so', f'{remote}/mxfp4-kernel/', timeout=30)

        upload_files = (
            'mxfp4_fused_fast.cpp', 'kt_host_copy.cpp', 'kt_prefill_opt.py',
            'prepare_tp2_sglang.py', 'launch.sh', 'bench_client.py', 'frozen-cases.json',
        )
        for fname in upload_files:
            staged = run / fname
            data = (HERE / fname).read_bytes()
            if not fname.endswith('.json'):
                data = data.replace(b'\r\n', b'\n')
            staged.write_bytes(data)
            command(['scp', '-q', '-o', 'BatchMode=yes', str(staged), f'taishan:{remote}/{fname}'], timeout=60)

        ssh('bash', '-n', f'{remote}/launch.sh')
        ssh('python3', '-m', 'py_compile', f'{remote}/prepare_tp2_sglang.py', f'{remote}/bench_client.py')
        patch_out = ssh('python3', f'{remote}/prepare_tp2_sglang.py', f'{remote}/sglang', remote, timeout=60)
        (run / 'tp2-patch-manifest.json').write_text(patch_out + '\n', encoding='utf-8')
        ssh('touch', f'{remote}/mxfp4-kernel/libmxfp4fast.so', f'{remote}/mxfp4-kernel/libkthostcopy.so')

        summaries = {}
        for phase in phases:
            run_phase(run, run_id, remote, phase, policy, fan_mode)
            summaries[phase] = json.loads((run / f'{phase}-summary.json').read_text(encoding='utf-8'))

        if container_state(ORIGINAL)['Running'] != before['Running']:
            raise RuntimeError('Original service status changed')
        comparison = compare_tp2_vs_tp1(summaries)
        all_passed = all(s['passed'] for s in summaries.values())
        write_json(run / 'summary.json', dict(
            passed=all_passed,
            run_id=run_id,
            phases=phases,
            comparison=comparison,
            results=summaries,
        ))
        write_json(status, dict(phase='complete', run_id=run_id, remote=remote, phases=phases, cleanup_verified=True))
        print('STEP 2B COMPLETE:', json.dumps(comparison, indent=2), flush=True)
        return 0
    except Exception as exc:
        print(f'FAILED: {exc}', file=sys.stderr, flush=True)
        write_json(status, dict(phase='failed', run_id=run_id, remote=remote, error=str(exc)))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

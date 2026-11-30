"""Local guarded runner for Step 2a: Cold/Warm Dual-Rank Prefill Profile + Single-Variable Decode Controls."""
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
    'base_c80': dict(cpuinfer=80, skip_r1=0),
    'exp_c88': dict(cpuinfer=88, skip_r1=0),
    'exp_skip_r1_zero': dict(cpuinfer=80, skip_r1=1),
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


def start_server_container(name: str, phase: str, remote: str):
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
    container_id = start_server_container(name, phase, remote)
    write_json(status, dict(phase=phase, state='running', run_id=run_id, remote=remote,
                            container=name, container_id=container_id, initial_fan_mode=fan_mode))
    bench_proc = None
    try:
        bench_cmd = [
            'ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'taishan',
            shlex.join(['python3', '-u', f'{remote}/bench_client.py', remote, name, phase,
                        str(cfg['cpuinfer']), str(cfg['skip_r1'])]),
        ]
        bench_log = (run / f'{phase}-bench.log').open('w', encoding='utf-8')
        bench_proc = subprocess.Popen(
            bench_cmd, stdout=bench_log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        deadline = time.monotonic() + 2400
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
                raise RuntimeError(f'Phase {phase} exceeded 2400s budget')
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


def build_comparisons(summaries: dict):
    base = summaries.get('base_c80')
    if not base:
        return {}
    base_by_tag = {r['tag']: r for r in base['results']}
    base_lp = base['logprob_probe']
    comps = {}
    for phase, summ in summaries.items():
        if phase == 'base_c80':
            continue
        by_tag = {r['tag']: r for r in summ['results']}
        deltas = {}
        for tag in ('warm_1k_1000', 'warm_4k_1000'):
            if tag in base_by_tag and tag in by_tag:
                b, x = base_by_tag[tag], by_tag[tag]
                deltas[tag] = dict(
                    ttft_delta_s=round(x['ttft_seconds'] - b['ttft_seconds'], 4),
                    tpot_delta_ms=round(x['tpot_ms'] - b['tpot_ms'], 3),
                    steady_200_delta_ms=round(x['steady_200_end_tpot_ms'] - b['steady_200_end_tpot_ms'], 3),
                    steady_400_delta_ms=round(x['steady_400_end_tpot_ms'] - b['steady_400_end_tpot_ms'], 3),
                    output_ids_match=(x['output_ids_sha256'] == b['output_ids_sha256']),
                    resident_digest_match=(x['resident_digest_sha256'] == b['resident_digest_sha256']),
                )
        lp = summ['logprob_probe']
        lp_ids_match = (lp['output_ids'] == base_lp['output_ids'])
        lp_max_diff = None
        if lp_ids_match and lp['output_token_logprobs'] and base_lp['output_token_logprobs']:
            lp_max_diff = max(
                abs(a[0] - b[0])
                for a, b in zip(lp['output_token_logprobs'], base_lp['output_token_logprobs'])
            )
        comps[f'{phase}_vs_base_c80'] = dict(
            deltas=deltas,
            logprob_ids_match=lp_ids_match,
            logprob_max_abs_diff=lp_max_diff,
        )
    return comps


def main():
    if len(sys.argv) < 3:
        print('Usage: run_step2a.py <run_id> <phase1> [phase2 ...]', file=sys.stderr)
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
            'prepare_tp2_sglang.py', 'launch.sh', 'bench_client.py',
        )
        for fname in upload_files:
            staged = run / fname
            data = (HERE / fname).read_bytes().replace(b'\r\n', b'\n')
            staged.write_bytes(data)
            command(['scp', '-q', '-o', 'BatchMode=yes', str(staged), f'taishan:{remote}/{fname}'], timeout=30)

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
        comparisons = build_comparisons(summaries)
        all_passed = all(s['passed'] for s in summaries.values())
        write_json(run / 'summary.json', dict(
            passed=all_passed,
            run_id=run_id,
            phases=phases,
            comparisons=comparisons,
            results=summaries,
        ))
        write_json(status, dict(phase='complete', run_id=run_id, remote=remote, phases=phases, cleanup_verified=True))
        return 0
    except Exception as exc:
        print(f'FAILED: {exc}', file=sys.stderr, flush=True)
        write_json(status, dict(phase='failed', run_id=run_id, remote=remote, error=str(exc)))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

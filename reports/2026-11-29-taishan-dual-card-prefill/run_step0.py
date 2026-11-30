"""Run a detached short probe with read-only monitoring of host cooling."""
import datetime as dt
import json
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-11-27-taishan-residency-ablation'))
from telemetry_policy import direct_sample, read_command
from thermal_policy import SustainedTemperature

SOURCE = '/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'
PHASES = ('hccl', 'single', 'ep2')
BMC_CHECK = 'ipmcget -d faninfo'


def command(args, timeout=20):
    result = subprocess.run(args, capture_output=True, text=True, encoding='utf-8', errors='replace',
                            timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed ({result.returncode}): {result.stderr.strip()}')
    return result.stdout.strip()


def ssh(*args, timeout=20):
    return command(['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
                    'taishan', shlex.join(args)], timeout)


def docker(*args, timeout=20):
    return ssh('sudo', '-n', 'docker', *args, timeout=timeout)


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def container_state(name):
    return json.loads(docker('inspect', '--format', '{{json .State}}', name))


def capture_container(run, stage, name, state):
    logs = ssh('bash', '-c', f'sudo -n docker logs {shlex.quote(name)} 2>&1')
    (run / f'{stage}.container.log').write_text(logs + '\n', encoding='utf-8')
    write_json(run / f'{stage}.container.json', state)


def telemetry(run, policy):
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
        raise RuntimeError('TaiShan NPU 2/5 must both be idle to start this probe')


def begin_phase(name, phase, remote):
    args = ['run', '-d', '--init', '--name', name, '--restart', 'no', '--network', 'host',
            '--ipc', 'host', '--privileged', '--security-opt', 'seccomp=unconfined',
            '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864', '--volumes-from', ORIGINAL + ':ro',
            '-v', remote + ':/experiment:rw', '-v', SOURCE + ':/reference:ro', '-w', '/experiment']
    devices = ['davinci2', 'davinci_manager', 'devmm_svm', 'hisi_hdc']
    if phase != 'single':
        devices.append('davinci5')
    for d in devices:
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch.sh', phase)


def collect(run, remote):
    names = ssh('find', remote, '-maxdepth', '1', '-type', 'f', '-name', '*-rank*.json', '-printf', '%f\n')
    for name in names.splitlines():
        command(['scp', '-q', '-o', 'BatchMode=yes', f'taishan:{remote}/{name}', str(run / name)])


def summarize(run):
    read = lambda name: json.loads((run / name).read_text(encoding='utf-8'))
    single = read('single-rank0.json')
    dual = [read(f'ep2-rank{rank}.json') for rank in (0, 1)]
    checks = {}
    for rank, row in enumerate(dual):
        key = str(rank)
        checks[key] = {part: single['hashes'][key][part] == actual
                       for part, actual in row['hashes'][key].items()}
    conversions = {}
    for metric in ('stage_ms', 'convert_ms', 'total_ms'):
        reference = [x[metric] for x in single['samples']]
        pair = [max(x[metric], y[metric]) for x, y in zip(*(r['samples'] for r in dual), strict=True)]
        conversions[metric] = dict(single_median=statistics.median(reference),
                                   ep2_max_rank_median=statistics.median(pair),
                                   speedup=statistics.median(reference) / statistics.median(pair))
    collectives = {}
    for mode, rows in (('graph', 1), ('eager', 1), ('eager', 1024), ('eager', 4096), ('graph', 4096)):
        values = [read(f'hccl-{mode}-{rows}-rank{rank}.json') for rank in (0, 1)]
        calls = values[0]['calls']
        samples = sorted(map(max, zip(*(r['samples_ms'] for r in values), strict=True)))
        med = statistics.median(samples)
        collectives[f'{mode}-{rows}'] = dict(calls=calls, median_ms=med, range_ms=[samples[0], samples[-1]],
                                             median_per_call_us=med * 1000 / calls)
    passed = all(all(x.values()) for x in checks.values())
    write_json(run / 'summary.json', dict(passed=passed, exact=checks, conversion=conversions, hccl=collectives))
    if not passed:
        raise RuntimeError(f'EP2 weight, scale or GMM hash mismatch: {checks}')


def main(run, run_id):
    remote = f'/data/deploy/{run_id}'
    status = run / 'status.json'
    policy = SustainedTemperature()
    stage = 'preflight'
    name = None
    created = False
    remote_created = False
    write_json(status, dict(phase=stage, run_id=run_id, remote=remote))
    try:
        fan_info, _, _ = read_command('taishan-ibmc', BMC_CHECK)
        match = re.search(r'Current mode:\s*(auto|manual)\b', fan_info, re.IGNORECASE)
        if not match:
            raise RuntimeError(f'Could not identify the current iBMC fan mode: {fan_info.strip()}')
        fan_mode = match[1].lower()
        (run / 'initial-fan-mode.txt').write_text(fan_info, encoding='utf-8')
        assert_idle(telemetry(run, policy))
        before = container_state(ORIGINAL)
        if before['Running']:
            raise RuntimeError(f'{ORIGINAL} is running')
        ssh('mkdir', remote)
        remote_created = True
        for path in ('step0_probe.py', 'launch.sh'):
            staged = run / path
            staged.write_bytes((HERE / path).read_bytes().replace(b'\r\n', b'\n'))
            command(['scp', '-q', '-o', 'BatchMode=yes', str(staged), f'taishan:{remote}/{path}'])
        ssh('bash', '-n', remote + '/launch.sh')
        ssh('python3', '-m', 'py_compile', remote + '/step0_probe.py')
        artifacts = [SOURCE + '/mxfp4-kernel/' + x for x in ('libmxfp4fast.so', 'libkthostcopy.so')]
        identities = ssh('sha256sum', *artifacts, remote + '/step0_probe.py', remote + '/launch.sh')
        (run / 'source-sha256.txt').write_text(identities + '\n', encoding='utf-8')
        for stage in PHASES:
            name = f'{run_id}-{stage}'
            assert_idle(telemetry(run, policy))
            created = True
            container_id = begin_phase(name, stage, remote)
            write_json(status, dict(phase=stage, run_id=run_id, remote=remote, container=name,
                                    container_id=container_id, initial_fan_mode=fan_mode))
            deadline = time.monotonic() + 235
            while True:
                telemetry(run, policy)
                state = container_state(name)
                if not state['Running']:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(f'Probe phase timed out: {stage}')
                time.sleep(2)
            capture_container(run, stage, name, state)
            if state['ExitCode'] != 0 or state['OOMKilled']:
                raise RuntimeError(f'{stage} container exit={state["ExitCode"]} OOMKilled={state["OOMKilled"]}')
            created = False
            collect(run, remote)
        stage = 'verification'
        summarize(run)
        assert_idle(telemetry(run, policy))
        if container_state(ORIGINAL)['Running'] != before['Running']:
            raise RuntimeError('Original service status changed during probe')
        write_json(status, dict(phase='complete', run_id=run_id, remote=remote, cleanup_verified=True))
        return 0
    except Exception as exc:
        print(f'{stage}: {exc}', file=sys.stderr, flush=True)
        cleanup_error = None
        try:
            if created:
                listing = docker('ps', '-a', '--filter', f'name=^{name}$', '--format', '{{.Names}}')
                if listing == name:
                    state = container_state(name)
                    if state['Running']:
                        docker('stop', '--time', '3', name)
                        state = container_state(name)
                    capture_container(run, stage, name, state)
                    if state['Running']:
                        raise RuntimeError(f'{name} is still running')
            if remote_created:
                collect(run, remote)
        except Exception as cleanup_exc:
            cleanup_error = str(cleanup_exc)
            print(f'Cleanup: {cleanup_error}', file=sys.stderr, flush=True)
        write_json(status, dict(phase='failed', failed_phase=stage, run_id=run_id,
                                remote=remote, error=str(exc), cleanup_error=cleanup_error))
        return 1


if __name__ == '__main__':
    run_id = sys.argv[1] if len(sys.argv) > 1 else dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime(
        'dual-prefill-%Y%m%d-%H%M%S-step0')
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=False)
    raise SystemExit(main(run, run_id))

"""Detached supervisor for Direction 3 Strata v3 with clean dsv4-tp1- remote/container naming."""
import argparse
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
KT = REPO / 'kt-kernel'
PREVIOUS = HERE.parent / '2026-11-27-taishan-residency-ablation'
V3_PREFILL = HERE.parent / '2026-11-27-taishan-prefill-opt'
V4_PREFILL = HERE.parent / '2026-11-28-taishan-prefill-v4-numa'
D3_PREV = HERE.parent / '2026-11-28-taishan-decode-d3-strata'

sys.path.insert(1, str(PREVIOUS))
spec = importlib.util.spec_from_file_location('residency_guard', PREVIOUS / 'run_guarded.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
guard = previous.guard
helpers = guard.helpers
guard.HERE = HERE
guard.PHASES = ('environment', 'base0', 'opt0', 'opt1', 'base1')

COMMON = (
    'runtime_support.py',
    'tp_runtime.py',
    'base_runtime.py',
    'prefill_gate.py',
    'prior_gate.py',
    'workload.py',
    'environment_probe.py',
    'kernel_probe.py',
    'ssh_transport.py',
    'telemetry_policy.py',
    'cleanup_policy.py',
    'thermal_policy.py',
    'transport_policy.py',
    'requests.json',
    'frozen-workloads.json',
    'weight-reference.json',
    'test_cleanup_policy.py',
    'test_thermal_policy.py',
)
FROM_V3_PREFILL = ('mxfp4_fused_fast.cpp',)
FROM_V4_PREFILL = ('kt_host_copy.cpp', 'kt_prefill_opt.py')
FROM_D3_PREV = ('prepare_candidate.py', 'strata_policy.py', 'd3_gate.py', 'test_strata_policy.py')
KT_PATCHES = {
    'kt_patch_cpuinfer.h': KT / 'cpu_backend' / 'cpuinfer.h',
    'kt_patch_worker_pool.h': KT / 'cpu_backend' / 'worker_pool.h',
    'kt_patch_worker_pool.cpp': KT / 'cpu_backend' / 'worker_pool.cpp',
    'kt_patch_moe_tp.hpp': KT / 'operators' / 'moe-tp.hpp',
    'kt_patch_moe.hpp': KT / 'operators' / 'llamafile' / 'moe.hpp',
    'kt_patch_ext_bindings.cpp': KT / 'ext_bindings.cpp',
    'kt_patch_experts_base.py': KT / 'python' / 'experts_base.py',
    'kt_patch_tinyblas_cpu_sgemm.inc': REPO / 'third_party' / 'llamafile' / 'tinyblas_cpu_sgemm.inc',
}
OWN = (
    'launch.sh',
    'kt_strata_residency.py',
    'hardware_gate.py',
    'remote_controller.py',
    'public-workloads.json',
    'experiment-plan.md',
)
BUNDLE = (*OWN, *FROM_D3_PREV, *FROM_V3_PREFILL, *FROM_V4_PREFILL, *KT_PATCHES.keys(), *COMMON)
SOURCES = {
    **{name: PREVIOUS / name for name in COMMON},
    **{name: V3_PREFILL / name for name in FROM_V3_PREFILL},
    **{name: V4_PREFILL / name for name in FROM_V4_PREFILL},
    **{name: D3_PREV / name for name in FROM_D3_PREV},
    **KT_PATCHES,
}


def collect_tp1_evidence(run_dir: Path, remote_dir: str) -> None:
    if not re.fullmatch(r'/data/deploy/dsv4-tp1-[a-z0-9-]+', remote_dir):
        raise RuntimeError(f'Unexpected tp1 experiment directory: {remote_dir}')
    dest = run_dir / 'remote'
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [
        'ssh', '-o', 'BatchMode=yes', 'taishan',
        f'tar -C {remote_dir} --exclude=sglang --exclude=kt-kernel-opt --exclude=pypkg_opt '
        f'--exclude=third_party --exclude=mxfp4-kernel --exclude=kernel_meta --exclude=__pycache__ -cf - .',
    ]
    res = subprocess.run(cmd, capture_output=True, check=True, timeout=180)
    with tarfile.open(fileobj=io.BytesIO(res.stdout), mode='r:') as tf:
        tf.extractall(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True, help='Run label; adds YYYYMMDD-HHMMSS in Asia/Shanghai when absent')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9-]+', args.run_id):
        parser.error('run-id must contain lowercase letters, digits or hyphens')
    args.run_id = helpers.make_run_id(args.run_id)
    helpers.RUN = HERE / 'runs' / args.run_id
    helpers.REMOTE = '/data/deploy/dsv4-tp1-' + args.run_id
    helpers.NAMES = [f'dsv4-tp1-{args.run_id}-{phase}' for phase in guard.PHASES]
    helpers.RUN.mkdir(parents=True, exist_ok=False)

    launched, misses, count = False, 0, 0
    policy = guard.SustainedTemperature()
    helpers.status('preflight', thermal_policy=guard.POLICY, cooling_status=str(guard.COOLING_STATUS))
    try:
        before, first = guard.cooling_sample()
        reason = policy.check(first['cards'], first['sampled_at'])
        if reason:
            raise RuntimeError(reason)
        helpers.atomic(helpers.RUN / 'cooling-service-before.json', before)
        helpers.atomic(helpers.RUN / 'thermal-policy.json', guard.POLICY)
        if helpers.ssh('taishan', f'test -e {helpers.REMOTE} && echo exists || echo absent').strip() != 'absent':
            raise RuntimeError('Remote trial directory already exists')
        helpers.ssh('taishan', f'mkdir {helpers.REMOTE}')
        for name in BUNDLE:
            content = Path(SOURCES.get(name, HERE / name)).read_bytes().replace(b'\r\n', b'\n')
            staged = helpers.RUN / name
            staged.write_bytes(content)
            result = subprocess.run(
                ['scp', '-q', '-o', 'BatchMode=yes', str(staged), 'taishan:' + helpers.REMOTE + '/' + name],
                capture_output=True,
                timeout=40,
            )
            if result.returncode:
                raise RuntimeError('Upload failed: ' + result.stderr.decode(errors='replace'))
        tests = helpers.ssh('taishan', f'cd {helpers.REMOTE} && python3 -m unittest discover -p "test_*.py" -v 2>&1', timeout=30)
        (helpers.RUN / 'remote-tests.stdout.log').write_text(tests, encoding='utf-8')
        helpers.ssh('taishan', f'touch {helpers.REMOTE}/heartbeat')
        helpers.status('launching_remote')
        launched = True
        remote_pid = helpers.ssh(
            'taishan',
            f'nohup python3 -u {helpers.REMOTE}/remote_controller.py > {helpers.REMOTE}/controller.stdout.log '
            f'2> {helpers.REMOTE}/controller.stderr.log < /dev/null & echo $!',
        ).strip()
        helpers.atomic(
            helpers.RUN / 'launch.json',
            dict(at=helpers.now(), remote_pid=remote_pid, remote=helpers.REMOTE, thermal_policy=guard.POLICY),
        )
        deadline = time.monotonic() + 3.5 * 3600 + 180
        transport = guard.TransportGrace(time.monotonic())
        remote = {'phase': 'starting'}
        while time.monotonic() < deadline:
            try:
                service, reading = guard.cooling_sample()
                count += 1
                reason = policy.check(reading['cards'], reading['sampled_at'])
                with (helpers.RUN / 'thermal.jsonl').open('a', encoding='utf-8') as output:
                    output.write(json.dumps(reading) + '\n')
                with (helpers.RUN / 'cooling-service-samples.jsonl').open('a', encoding='utf-8') as output:
                    output.write(json.dumps(dict(at=helpers.now(), service=service)) + '\n')
                if reason:
                    guard.emergency_stop(reason)
                    helpers.status('aborted_thermal_or_telemetry', reason=reason, samples=count)
                    try:
                        collect_tp1_evidence(helpers.RUN, helpers.REMOTE)
                    except Exception as exc:
                        print(f'Evidence collection: {exc}', flush=True)
                    return 1
                misses = 0
            except Exception as exc:
                policy.invalidate()
                misses += 1
                with (helpers.RUN / 'thermal.jsonl').open('a', encoding='utf-8') as output:
                    output.write(json.dumps(dict(at=helpers.now(), error=str(exc), misses=misses)) + '\n')
                if misses >= 2:
                    raise RuntimeError(f'Two actual cooling telemetry reads failed: {exc}') from exc
                time.sleep(5)
                continue
            try:
                remote = guard.heartbeat_status(timeout=transport.timeout(time.monotonic()))
                transport.success(time.monotonic())
            except Exception as exc:
                at = time.monotonic()
                expired = transport.failure(at)
                fields = dict(
                    at=helpers.now(),
                    error=str(exc),
                    failures=transport.failures,
                    seconds_since_heartbeat=at - transport.last_success,
                )
                with (helpers.RUN / 'transport.jsonl').open('a', encoding='utf-8') as output:
                    output.write(json.dumps(fields) + '\n')
                helpers.status('reconnecting', samples=count, transport=fields, remote_status=remote)
                if expired:
                    raise RuntimeError('No acknowledged SSH heartbeat for 75 seconds; remote watchdog active') from exc
                time.sleep(2)
                continue
            helpers.atomic(helpers.RUN / 'remote-status.json', remote)
            helpers.status('running', samples=count, remote_status=remote, last=reading)
            if remote['phase'] in guard.TERMINAL:
                retrieval_error = None
                try:
                    collect_tp1_evidence(helpers.RUN, helpers.REMOTE)
                except Exception as exc:
                    retrieval_error = str(exc)
                helpers.status(
                    remote['phase'],
                    samples=count,
                    remote_status=remote,
                    results_downloaded=retrieval_error is None,
                    retrieval_error=retrieval_error,
                )
                return 0 if remote['phase'] == 'complete' else 1
            time.sleep(5)
        raise TimeoutError('Detached experiment exceeded time budget')
    except Exception as exc:
        if launched:
            try:
                guard.emergency_stop(str(exc))
            except Exception as stop_error:
                print(f'Emergency stop could not reach host: {stop_error}', flush=True)
        helpers.status('failed', error=str(exc), samples=count)
        return 1


if __name__ == '__main__':
    previous.validate_local_inputs()
    raise SystemExit(main())

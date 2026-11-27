"""Reuse the detached observer, reading the current cooling service contract."""
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from telemetry_policy import sample_from_service
from ssh_transport import ssh
from collect_evidence import collect
from status_io import atomic_json

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/'2026-11-24-taishan-tp2-expert64'
sys.path.insert(1, str(PREVIOUS))
spec = importlib.util.spec_from_file_location('baseline_hit_guard', PREVIOUS/'run_guarded.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)
guard.HERE = HERE
guard.helpers.ssh = ssh
guard.helpers.atomic = atomic_json


def collect_current_evidence():
    return collect(guard.helpers.RUN, guard.helpers.REMOTE)


guard.helpers.collect = collect_current_evidence
guard.PHASES = ('environment', 'a0', 'o0', 'f0', 'u0', 'u1', 'f1', 'o1', 'a1')
guard.BUNDLE = ('remote_controller.py', 'runtime_support.py', 'tp_runtime.py', 'base_runtime.py',
    'launch.sh', 'prepare_candidate.py', 'kt_ablation.py', 'base_residency.py', 'residency_policy.py',
    'test_ablation.py', 'finalize_evidence.py', 'prefill_gate.py', 'prior_gate.py', 'workload.py', 'environment_probe.py',
    'kernel_probe.py', 'hardware_gate.py', 'probe_contract.py', 'telemetry_policy.py',
    'test_recovery.py', 'ssh_transport.py', 'cleanup_policy.py', 'test_cleanup_policy.py',
    'thermal_policy.py', 'test_thermal_policy.py', 'transport_policy.py', 'requests.json',
    'frozen-workloads.json', 'weight-reference.json', 'placement-plan.json', 'experiment-plan.md',
    'resume_checkpoint.py', 'test_checkpoint.py')

guard.SOURCES = {}


def cooling_sample():
    value = json.loads(guard.COOLING_STATUS.read_text(encoding='utf-8'))
    reading = sample_from_service(value)
    reading['thermal_policy'] = guard.POLICY
    return value, reading


guard.cooling_sample = cooling_sample


def validate_local_inputs():
    manifest = json.loads((HERE/'inputs-manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        path = HERE/name
        if not path.is_file():
            raise RuntimeError('Required local input missing; see README.md: '+name)
        if (path.stat().st_size != expected['bytes'] or
                hashlib.sha256(path.read_bytes()).hexdigest() != expected['sha256']):
            raise RuntimeError('Local input identity mismatch: '+name)


if __name__ == '__main__':
    validate_local_inputs()
    raise SystemExit(guard.main())

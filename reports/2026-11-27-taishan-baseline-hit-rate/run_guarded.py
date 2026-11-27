"""Reuse the detached observer, reading the current cooling service contract."""
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/'2026-11-24-taishan-tp2-expert64'
sys.path.insert(1, str(PREVIOUS))
spec = importlib.util.spec_from_file_location('baseline_hit_guard', PREVIOUS/'run_guarded.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)
guard.HERE = HERE
guard.PHASES = ('environment', 'baseline')
guard.BUNDLE = ('remote_controller.py', 'runtime_support.py', 'tp_runtime.py', 'base_runtime.py',
    'launch.sh', 'prepare_candidate.py', 'kt_route_audit.py', 'route_analysis.py', 'test_route_analysis.py',
    'prefill_gate.py', 'prior_gate.py', 'workload.py', 'environment_probe.py', 'kernel_probe.py',
    'cleanup_policy.py', 'test_cleanup_policy.py',
    'thermal_policy.py', 'test_thermal_policy.py', 'transport_policy.py', 'requests.json',
    'frozen-workloads.json', 'weight-reference.json', 'reference-output-ids.json', 'experiment-plan.md')
guard.SOURCES = {}


def cooling_sample():
    value = json.loads(guard.COOLING_STATUS.read_text(encoding='utf-8'))
    sampled = dt.datetime.fromisoformat(value['sample']['timestamp_utc'])
    age = (dt.datetime.now(dt.timezone.utc) - sampled).total_seconds()
    fans = value['sample']['fans_rpm']
    if (value['status'] != 'running' or not value['sample_valid'] or not 0 <= age < 30 or
            value.get('controls_workloads') is not False or len(fans) != 4 or min(fans.values()) < 4500):
        raise RuntimeError('Existing cooling service or telemetry is invalid/stale')
    return value, dict(at=guard.helpers.now(), cards=value['sample']['npus'], fans=fans,
        sampled_at=sampled.timestamp(), cooling_pid=value['pid'], fan_target=value.get('target'),
        thermal_policy=guard.POLICY)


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

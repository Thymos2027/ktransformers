"""Inherit the reviewed detached supervisor for Streaming Prefill optimization A/B."""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / '2026-11-27-taishan-residency-ablation'
sys.path.insert(1, str(PREVIOUS))
spec = importlib.util.spec_from_file_location('residency_guard', PREVIOUS / 'run_guarded.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
guard = previous.guard
guard.HERE = HERE
guard.PHASES = ('environment', 'base0', 'opt0', 'opt1', 'base1')

COMMON = (
    'runtime_support.py',
    'tp_runtime.py',
    'base_runtime.py',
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
OWN = (
    'remote_controller.py',
    'launch.sh',
    'prepare_candidate.py',
    'mxfp4_fused_fast.cpp',
    'kt_prefill_opt.py',
    'hardware_gate.py',
    'prefill_gate.py',
    'analyze_results.py',
    'test_prefill_opt.py',
    'experiment-plan.md',
)
guard.BUNDLE = (*OWN, *COMMON)
guard.SOURCES = {name: PREVIOUS / name for name in COMMON}


if __name__ == '__main__':
    previous.validate_local_inputs()
    raise SystemExit(guard.main())

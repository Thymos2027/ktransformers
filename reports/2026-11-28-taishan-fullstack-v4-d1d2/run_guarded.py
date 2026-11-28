"""Inherit the reviewed detached supervisor for Full-Stack Merge (Prefill v4 + Decode D1+D2)."""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
KT = REPO / 'kt-kernel'
PREVIOUS = HERE.parent / '2026-11-27-taishan-residency-ablation'
V3_DIR = HERE.parent / '2026-11-27-taishan-prefill-opt'
V4_DIR = HERE.parent / '2026-11-28-taishan-prefill-v4-numa'
D1_DIR = HERE.parent / '2026-11-28-taishan-decode-d1-cpp-callback'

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
FROM_V3 = (
    'mxfp4_fused_fast.cpp',
)
FROM_V4 = (
    'kt_host_copy.cpp',
    'kt_prefill_opt.py',
)
FROM_D1 = (
    'analyze_results.py',
)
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
    'prepare_candidate.py',
    'fullstack_gate.py',
    'hardware_gate.py',
    'remote_controller.py',
    'experiment-plan.md',
)
guard.BUNDLE = (*OWN, *FROM_V3, *FROM_V4, *FROM_D1, *KT_PATCHES.keys(), *COMMON)
guard.SOURCES = {
    **{name: PREVIOUS / name for name in COMMON},
    **{name: V3_DIR / name for name in FROM_V3},
    **{name: V4_DIR / name for name in FROM_V4},
    **{name: D1_DIR / name for name in FROM_D1},
    **KT_PATCHES,
}


if __name__ == '__main__':
    previous.validate_local_inputs()
    raise SystemExit(guard.main())

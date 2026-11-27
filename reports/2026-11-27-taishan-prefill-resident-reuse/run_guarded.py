"""Inherit the reviewed hidden supervisor and freeze every uploaded source."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'2026-11-27-taishan-residency-ablation'
sys.path.insert(1,str(PREVIOUS))
spec=importlib.util.spec_from_file_location('residency_guard',PREVIOUS/'run_guarded.py')
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
guard=previous.guard
guard.HERE=HERE
guard.PHASES=('environment','a0','f0','r0','r1','f1','a1')
ALIASES={'ablation_prepare.py':'prepare_candidate.py','ablation_base.py':'kt_ablation.py',
         'ablation_gate.py':'prefill_gate.py','original_hardware_gate.py':'hardware_gate.py'}
COMMON=('runtime_support.py','tp_runtime.py','base_runtime.py','base_residency.py','residency_policy.py',
    'finalize_evidence.py','prior_gate.py','workload.py','environment_probe.py','kernel_probe.py',
    'probe_contract.py','ssh_transport.py','telemetry_policy.py','cleanup_policy.py','thermal_policy.py',
    'transport_policy.py','requests.json','frozen-workloads.json','weight-reference.json','placement-plan.json',
    'test_recovery.py','test_cleanup_policy.py','test_thermal_policy.py')
OWN=('remote_controller.py','launch.sh','prepare_candidate.py','kt_ablation.py','prefill_gate.py',
     'hardware_gate.py','test_reuse.py','output-reference.json','experiment-plan.md','source-manifest.json')
guard.BUNDLE=(*OWN,*ALIASES,*COMMON)
guard.SOURCES={name:PREVIOUS/name for name in COMMON}
guard.SOURCES.update({name:PREVIOUS/original for name,original in ALIASES.items()})


def validate_inputs():
    previous.validate_local_inputs()
    manifest=json.loads((HERE/'source-manifest.json').read_text(encoding='utf-8'))
    for name,expected in manifest['payload_sha256'].items():
        source=Path(guard.SOURCES.get(name,HERE/name))
        if hashlib.sha256(source.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=expected:
            raise ValueError('Payload identity changed: '+name)


if __name__=='__main__':
    validate_inputs()
    raise SystemExit(guard.main())

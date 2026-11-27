"""CPU contract checks; actual weight and graph checks run on NPU before timing."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'2026-11-27-taishan-residency-ablation'
if PREVIOUS.exists():sys.path.insert(1,str(PREVIOUS))


def load(name,local,original):
    path=HERE/local if (HERE/local).exists() else PREVIOUS/original
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


load('ablation_gate','ablation_gate.py','prefill_gate.py')
load('ablation_prepare','ablation_prepare.py','prepare_candidate.py')
import prefill_gate as gate
import prepare_candidate
pkg=types.ModuleType('_reuse_contract');pkg.__path__=[str(HERE),str(PREVIOUS)]
sys.modules[pkg.__name__]=pkg
load(pkg.__name__+'.ablation_base','ablation_base.py','kt_ablation.py')
runtime_module=load(pkg.__name__+'.kt_ablation','kt_ablation.py','kt_ablation.py')


def audit(reuse=False,check=False):
    return dict(mode='fixed',prompt_tokens=1024,control=dict(kind='warmup' if check else 'formal'),
        cache_bytes=45881982976,observed=False,route_999=None,promotions=0,transfer_bytes=0,
        cache_hits=0,cache_misses=0,epochs=0,prefill_reuse=reuse,
        reused_layers=list(range(43)) if reuse else [],captured_addresses_stable=True,
        fixed_transfer_bytes=0,expert_h2d_bytes=0,
        weight_check=dict(passed=True,experts=1376,bytes=1376*25182208) if check else None)


def log():
    return '\n'.join(f'[KT PREFILL AUDIT] layer={i} tokens=1024 handled=True' for i in range(43))+\
        '\ninline resident:\n[KT ABLATION] {"event":"fixed_applied"}'


class Contracts(unittest.TestCase):
    def test_reuse_rejects_any_prepared_expert_upload(self):
        value=audit(True)
        self.assertTrue(gate.audit_request(log(),'r0',1024,value,'formal')['passed'])
        value['expert_h2d_bytes']=1
        with self.assertRaisesRegex(RuntimeError,'upload'):gate.audit_request(log(),'r0',1024,value,'formal')

    def test_all_43_layers_are_required(self):
        value=audit(True);value['reused_layers'].pop()
        with self.assertRaisesRegex(RuntimeError,'Incomplete'):gate.audit_request(log(),'r0',1024,value,'formal')

    def test_full_weight_check_is_required_before_measurement(self):
        value=audit(True,True)
        self.assertTrue(gate.audit_request(log(),'r0',1024,value,'weight_check')['passed'])
        value['weight_check']['experts']-=1
        with self.assertRaisesRegex(RuntimeError,'verification'):gate.audit_request(log(),'r0',1024,value,'weight_check')

    def test_weight_reads_cannot_leak_into_formal_timing(self):
        value=audit(True);value['weight_check']={'passed':True}
        with self.assertRaisesRegex(RuntimeError,'leaked'):gate.audit_request(log(),'r0',1024,value,'formal')

    def test_changed_greedy_history_stops_the_comparison(self):
        reference={'profiles':{'1024':{'f0':[1,2,3]}}}
        row=dict(phase='r0',usage=dict(prompt_tokens=1024,completion_tokens=3),output_ids=[1,4,3])
        with self.assertRaisesRegex(RuntimeError,'Output IDs'):gate.check_output(row,reference)
        row['output_ids']=[1,2,3];gate.check_output(row,reference)

    def test_reuse_selects_frozen_order_without_host_upload(self):
        runtime=object.__new__(runtime_module.Runtime)
        runtime.active=True;runtime.prompt_tokens=1024;runtime.reused_layers=[]
        target=object();runtime.targets={0:{'1024':target}}
        stream=types.ModuleType(pkg.__name__+'.kt_stream_prefill')
        with patch.dict(sys.modules,{stream.__name__:stream}),patch.object(runtime_module,'REUSE',True):
            self.assertIs(runtime.select(0,None,32),target)
            with self.assertRaisesRegex(RuntimeError,'ordered'):runtime.select(0,None,32)

    def test_candidate_patch_requires_a_unique_selection_site(self):
        with self.assertRaises(ValueError):prepare_candidate.once('duplicate duplicate','duplicate','new')


if __name__=='__main__':unittest.main()

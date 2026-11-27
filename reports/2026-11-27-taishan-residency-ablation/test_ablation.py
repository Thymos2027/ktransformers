"""Safety, calibration and execution evidence contracts; no accelerator mocks of performance."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import prefill_gate as gate
from residency_policy import Promotion, transact

HERE = Path(__file__).resolve().parent
package = types.ModuleType('_ablation_ut')
package.__path__ = [str(HERE)]
sys.modules[package.__name__] = package
spec = importlib.util.spec_from_file_location('_ablation_ut.kt_ablation', HERE/'kt_ablation.py')
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


def audit(mode='observe',kind='formal'):
    return dict(mode=mode,prompt_tokens=1024,control=dict(kind=kind),cache_bytes=1024,
        observed=True,route_999=dict(choices=999*43*6,hits=100),promotions=0,
        transfer_bytes=0,cache_misses=0,epochs=0)


def stream_log():
    return '\n'.join(f'[KT PREFILL AUDIT] layer={i} tokens=1024 handled=True' for i in range(43))+'\ninline resident:'


class Contracts(unittest.TestCase):
    def test_calibration_and_cache_cover_all_fixed_experts(self):
        value=ablation.load_plan(HERE/'placement-plan.json')
        self.assertEqual(value['profiles']['1024']['calibration_decode_steps'],256)
        self.assertLess(value['estimated_prepared_gib'],64)

    def test_unprepared_fixed_expert_is_rejected(self):
        value=json.loads((HERE/'placement-plan.json').read_text())
        l=0;e=value['profiles']['1024']['residents'][l][0]
        value['prepared_experts'].remove([l,e])
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'plan.json';p.write_text(json.dumps(value))
            with self.assertRaises(ValueError):ablation.load_plan(p)

    def test_formal_cold_miss_stops_before_conversion(self):
        runtime=object.__new__(ablation.Runtime)
        runtime.active=True;runtime.cache={};runtime.allow_prepare=False
        with self.assertRaisesRegex(RuntimeError,'Cold expert'):
            runtime.prepare(Promotion(1,0,0,44,1))

    def test_failed_physical_copy_never_publishes(self):
        actions=[]
        def copy_weight(item,bundle):
            actions.append('copy');raise RuntimeError('copy failed')
        with self.assertRaises(RuntimeError):
            transact([1],lambda _:object(),copy_weight,lambda:actions.append('fence'),lambda _:actions.append('publish'))
        self.assertEqual(actions,['copy','fence'])

    def test_observe_only_has_no_transfers(self):
        self.assertTrue(gate.audit_request(stream_log(),'o0',1024,audit(),'formal')['passed'])
        bad=audit();bad['transfer_bytes']=1
        with self.assertRaises(RuntimeError):gate.audit_request(stream_log(),'o0',1024,bad,'formal')

    def test_missing_route_snapshot_is_rejected(self):
        bad=audit();bad['route_999']=None
        with self.assertRaises(RuntimeError):gate.audit_request(stream_log(),'o0',1024,bad,'formal')

    def test_formal_cold_preparation_is_rejected(self):
        bad=audit();bad['cache_misses']=1
        with self.assertRaises(RuntimeError):gate.audit_request(stream_log(),'o0',1024,bad,'formal')

    def test_online_requires_all_boundaries(self):
        bad=audit('online');bad['epochs']=30
        with self.assertRaises(RuntimeError):gate.audit_request(stream_log(),'u0',1024,bad,'formal')

    def test_fixed_arm_requires_applied_weights(self):
        bad=audit('fixed');bad['observed']=False
        with self.assertRaises(RuntimeError):gate.audit_request(stream_log(),'f0',1024,bad,'formal')

    def test_online_update_observation_must_precede_publication(self):
        row=audit('online');row['epochs']=31;row['promotions']=248;row['transfer_bytes']=248*25182208
        updates=[dict(event='update',completed_decodes=32*i,promotions=8,route_choices=32*i*43*6) for i in range(1,32)]
        log=stream_log()+'\n'+'\n'.join('[KT ABLATION] '+json.dumps(u) for u in updates)
        self.assertTrue(gate.audit_request(log,'u0',1024,row,'formal')['passed'])
        updates[-1]['route_choices']-=6
        log=stream_log()+'\n'+'\n'.join('[KT ABLATION] '+json.dumps(u) for u in updates)
        with self.assertRaises(RuntimeError):gate.audit_request(log,'u0',1024,row,'formal')


if __name__=='__main__':unittest.main()

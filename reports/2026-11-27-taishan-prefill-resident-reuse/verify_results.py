"""Recompute completed first-stage results from raw requests and physical audits."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'2026-11-27-taishan-residency-ablation'
sys.path.insert(1,str(PREVIOUS))
spec=importlib.util.spec_from_file_location('ablation_gate',PREVIOUS/'prefill_gate.py')
base=importlib.util.module_from_spec(spec);sys.modules['ablation_gate']=base;spec.loader.exec_module(base)
import prefill_gate as gate
from cleanup_policy import is_clean


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def verify(run):
    root=run/'remote';status=read(root/'status.json')
    if status['phase']!='complete' or not status['cleanup_verified']:
        raise ValueError('Run did not finish and clean up; inspect failure/status before interpreting samples')
    manifest=read(root/'artifact-manifest.json')
    for name,digest in manifest.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Evidence identity mismatch: '+name)
    if read(root/'deployed-source-sha256.json')!=read(root/'candidate.json')['after']:
        raise ValueError('Deployed source identity differs')
    payload=read(root/'source-manifest.json')['payload_sha256']
    for name,expected in payload.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Uploaded payload differs from its frozen identity: '+name)
    ref=read(root/'output-reference.json');frozen=read(root/'frozen-workloads.json')
    cases=[next(c for c in frozen['prefill'] if c['prompt_tokens']==n) for n in (1024,4096)]
    rows=[json.loads(l) for l in (root/'requests.jsonl').read_text(encoding='utf-8').splitlines()]
    checks=[json.loads(l) for l in (root/'weight-check-requests.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(checks)!=12 or {(r['phase'],r['case']) for r in checks}!={(p,c['name']) for p in gate.PHASES for c in cases}:
        raise ValueError('Missing independent weight checks')
    plan=read(root/'placement-plan.json')
    hardware=read(root/'prefill-reuse-hardware-gate.json')
    if (not hardware['passed'] or not hardware['gather_weights_scales_exact']
            or not hardware['stable_addresses'] or hardware['graph_replays']!=5):
        raise ValueError('Required physical gather/graph gate did not pass')
    for phase in gate.PHASES:
        log=(root/'logs'/f'{phase}.log').read_text(encoding='utf-8',errors='replace').partition('SIGTERM received.')[0]
        if gate.startup(log,phase)!=read(root/f'{phase}-startup-audit.json'):
            raise ValueError('Startup audit differs: '+phase)
        if gate.capacity(log,read(root/f'{phase}-server-info.json'))!=read(root/f'{phase}-capacity-audit.json'):
            raise ValueError('KV capacity audit differs: '+phase)
        if not read(root/f'{phase}-complete.json')['passed']:
            raise ValueError('Independent load was incomplete: '+phase)
        clean=read(root/f'{phase}-cleanup.json')
        if not clean['passed'] or not is_clean(clean):raise ValueError('Incomplete cleanup: '+phase)
    for row in [*rows,*checks]:
        case=next(c for c in cases if c['name']==row['case'])
        diagnostic=row['kind']=='weight_check'
        count=1 if diagnostic else 1000
        if (row['usage']!={'prompt_tokens':case['prompt_tokens'],'completion_tokens':count}
                or not row['done'] or row['finish_reason']!='length'
                or len(row['output_ids'])!=count):
            raise ValueError('Request completeness or diagnostic identity changed')
        if not diagnostic and row['kind']!=('warmup' if row['iteration']==0 else 'formal'):
            raise ValueError('Warmup/formal identity changed')
        params=row['payload']['sampling_params']
        if (row['payload']['input_ids']!=case['token_ids'] or params['temperature']!=0
                or params['max_new_tokens']!=count or not params['ignore_eos']):
            raise ValueError('Frozen performance payload changed')
        if (hashlib.sha256(row['content'].encode()).hexdigest()!=row['content_sha256']
                or len(row['content'])!=row['content_characters']):
            raise ValueError('Output text identity changed')
        gate.check_output(row,ref)
        audit=read(root/row['audit_file'])
        if audit!=row['ablation_audit']['audit'] or not row['ablation_audit']['passed']:
            raise ValueError('Request and saved audit disagree')
        control=dict(kind='warmup' if diagnostic else row['kind'],case=row['case'],iteration=row['iteration'])
        if diagnostic:control['verify_weights']=row['phase'][0] in ('f','r')
        if (audit['control']!=control or audit['observed'] or audit['cache_misses']
                or audit['promotions'] or audit['transfer_bytes']
                or not audit['captured_addresses_stable']):
            raise ValueError('Request audit identity or execution path changed')
        if row['kind']!='weight_check':
            checked=gate.validate_request(row,row['usage']['prompt_tokens'])
            if checked['window_tpot_ms']!=row['window_tpot_ms']:raise ValueError('Raw event timing differs')
            if (not math.isclose(row['decode_tokens_per_second'],1000/row['tpot_ms'],rel_tol=1e-12)
                    or row['total_seconds']<row['token_events'][-1]['seconds']):
                raise ValueError('Decode rate or total time differs from raw endpoints')
        if row['phase'][0] in ('f','r'):
            desired={str(i):ids for i,ids in enumerate(plan['profiles'][str(row['usage']['prompt_tokens'])]['residents'])}
            if audit['initial_slots']!=desired or audit['final_slots']!=desired:
                raise ValueError('Fixed resident set changed')
        if row['phase'].startswith('r') and (audit['reused_layers']!=list(range(43))
                or audit['expert_h2d_bytes'] or audit['fixed_transfer_bytes'] or audit['cache_hits']):
            raise ValueError('Direct reuse did not eliminate the end-prefill expert upload')
        if row['kind']=='weight_check' and row['phase'][0] in ('f','r'):
            check=audit['weight_check']
            if not check['passed'] or check['experts']!=1376 or check['bytes']!=1376*25182208:
                raise ValueError('Full resident byte check missing')
        elif audit['weight_check'] is not None:raise ValueError('Physical reads leaked into performance')
    summary=gate.summarize(rows,cases)
    if summary!=read(root/'summary.json'):raise ValueError('Recomputed summary differs')
    comparisons=[]
    for case in cases:
        for repetition in ('0','1'):
            group={g['phase'][0]:g['metrics'] for g in summary['groups']
                   if g['case']==case['name'] and g['phase'].endswith(repetition)}
            comparisons.append(dict(case=case['name'],repetition=repetition,
                reuse_minus_fixed={k:group['r'][k]-group['f'][k] for k in ('ttft_seconds','tpot_ms','total_seconds')},
                reuse_minus_baseline={k:group['r'][k]-group['a'][k] for k in ('ttft_seconds','tpot_ms','total_seconds')}))
    result=dict(passed=True,verified_evidence_files=len(manifest),verified_sources=len(read(root/'candidate.json')['after']),
        verified_payload_files=len(payload),independently_verified_loads=len(gate.PHASES),
        performance_requests=len(rows),formal_requests=sum(r['kind']=='formal' for r in rows),
        warmup_requests=sum(r['kind']=='warmup' for r in rows),
        physical_weight_checks=sum(c['ablation_audit']['audit']['weight_check'] is not None for c in checks),
        diagnostic_requests=len(checks),summary=summary,
        per_start_comparisons=comparisons,quality_accepted=False,
        scope='Local raw evidence only; fresh remote source/cleanup attestation remains a separate check')
    (run/'reviewed-results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':print(json.dumps(verify(Path(sys.argv[1])),indent=2))

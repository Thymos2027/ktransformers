"""Recompute local request results and verify the detached run's saved evidence."""
import hashlib
import json
import math
from pathlib import Path
import sys

import prefill_gate
from cleanup_policy import is_clean


def verify(run):
    remote=run/'remote'
    status=json.loads((remote/'status.json').read_text())
    if status['phase']!='complete' or not status['cleanup_verified']:
        raise ValueError('Run did not finish and clean up; inspect failure.json and status.json')
    manifest=json.loads((remote/'artifact-manifest.json').read_text())
    for name,expected in manifest.items():
        if hashlib.sha256((remote/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Evidence SHA mismatch: '+name)
    source=json.loads((remote/'candidate.json').read_text())['after']
    if json.loads((remote/'deployed-source-sha256.json').read_text())!=source:
        raise ValueError('Deployed source identity mismatch')
    frozen=json.loads((remote/'frozen-workloads.json').read_text())
    cases=[next(c for c in frozen['prefill'] if c['prompt_tokens']==n) for n in (1024,4096)]
    rows=[json.loads(l) for l in (remote/'requests.jsonl').read_text().splitlines()]
    plan=json.loads((remote/'placement-plan.json').read_text())
    for phase in prefill_gate.PHASES:
        log=(remote/'logs'/f'{phase}.log').read_text(errors='replace').partition('SIGTERM received.')[0]
        startup=prefill_gate.startup(log,phase)
        if startup!=json.loads((remote/f'{phase}-startup-audit.json').read_text()):
            raise ValueError('Startup evidence differs from the saved audit: '+phase)
        if (startup['prepared']['experts']!=len(plan['prepared_experts']) or
                startup['prepared']['cache_bytes']!=len(plan['prepared_experts'])*plan['prepared_expert_bytes']):
            raise ValueError('Common startup cache differs from the frozen plan: '+phase)
        capacity=prefill_gate.capacity(log,json.loads((remote/f'{phase}-server-info.json').read_text()))
        if capacity!=json.loads((remote/f'{phase}-capacity-audit.json').read_text()):
            raise ValueError('Capacity evidence differs from the saved audit: '+phase)
        cleanup=json.loads((remote/f'{phase}-cleanup.json').read_text())
        if not cleanup['passed'] or not is_clean(cleanup):
            raise ValueError('An independent load did not clean up: '+phase)
        if not json.loads((remote/f'{phase}-complete.json').read_text())['passed']:
            raise ValueError('An independent load did not finish: '+phase)

    def verify_request(row):
        case=next(c for c in cases if c['name']==row['case'])
        checked=prefill_gate.validate_request(row,case['prompt_tokens'])
        if checked['window_tpot_ms']!=row['window_tpot_ms']:
            raise ValueError('Window timing differs from observed token endpoints')
        times={e['completion_tokens']:e['seconds'] for e in row['token_events']}
        evaluation=1000*(times[1000]-times[257])/743 if 257 in times else None
        if evaluation!=row['evaluation_257_1000_tpot_ms']:
            raise ValueError('Evaluation timing differs from raw token-number endpoints')
        if (not math.isclose(row['decode_tokens_per_second'],1000/row['tpot_ms'],rel_tol=1e-12)
                or row['total_seconds']<times[1000]):
            raise ValueError('Decode rate or total wall time is inconsistent')
        if (not math.isfinite(row['server_prefill_seconds']) or row['server_prefill_seconds']<=0
                or not math.isclose(row['server_prefill_tokens_per_second'],
                    case['prompt_tokens']/row['server_prefill_seconds'],rel_tol=1e-12)):
            raise ValueError('Server prefill timing is inconsistent')
        if (hashlib.sha256(row['content'].encode()).hexdigest()!=row['content_sha256']
                or len(row['content'])!=row['content_characters']):
            raise ValueError('Output text identity changed')
        payload=row['payload']
        if (payload['input_ids']!=case['token_ids'] or payload['sampling_params']['temperature']!=0
                or payload['sampling_params']['max_new_tokens']!=1000
                or not payload['sampling_params']['ignore_eos']):
            raise ValueError('Request differs from the frozen performance workload')
        audit=json.loads((remote/row['audit_file']).read_text())
        if audit!=row['ablation_audit']['audit']:
            raise ValueError('Saved audit differs from request record')
        expected_control=dict(kind=row['kind'],case=row['case'],iteration=row['iteration'])
        mode=prefill_gate.MODES[row['phase'][0]]
        if (audit['control']!=expected_control or audit['mode']!=mode
                or row['mode']!=mode or audit['prompt_tokens']!=case['prompt_tokens']):
            raise ValueError('Request and audit identities differ')
        if row['kind']!='warmup' and audit['cache_misses']:
            raise ValueError('Cold preparation leaked into a measured or diagnostic request')
        observed=mode in ('observe','online') or row['kind']=='diagnostic'
        if audit['observed']!=observed:
            raise ValueError('Wrong observation path')
        if observed and (audit['route_999'] is None or audit['route_999']['choices']!=999*43*6):
            raise ValueError('Incomplete route observation')
        for key in ('initial_slots','final_slots'):
            slots=audit[key]
            if (set(slots)!={str(i) for i in range(43)} or
                    any(len(v)!=32 or len(set(v))!=32 for v in slots.values())):
                raise ValueError('Invalid K32 resident set')
        if mode!='online' and (audit['initial_slots']!=audit['final_slots']
                or audit['promotions'] or audit['transfer_bytes'] or row['ablation_audit']['updates']):
            raise ValueError('An arm without online replacement changed residency')
        if mode=='online':
            updates=row['ablation_audit']['updates']
            if (len(updates)!=31 or audit['epochs']!=31 or
                    audit['promotions']!=sum(u['promotions'] for u in updates) or
                    audit['transfer_bytes']!=audit['promotions']*plan['prepared_expert_bytes']):
                raise ValueError('Online update totals differ from the frozen copy contract')
            for index,update in enumerate(updates,1):
                if (update['completed_decodes']!=32*index or not 0<=update['promotions']<=8
                        or update['route_choices']!=32*index*43*6):
                    raise ValueError('Online update boundary or observation budget changed')
        if mode=='fixed':
            desired={str(i):v for i,v in enumerate(plan['profiles'][str(case['prompt_tokens'])]['residents'])}
            if audit['initial_slots']!=desired:
                raise ValueError('Fixed resident set differs from the calibration plan')

    for row in rows:
        if row['kind']!=('warmup' if row['iteration']==0 else 'formal'):
            raise ValueError('Warmup/formal identity changed')
        verify_request(row)
    for case in cases:
        controls=[r for r in rows if r['case']==case['name'] and r['phase'][0] in ('a','o')]
        if len({json.dumps(r['ablation_audit']['audit']['initial_slots'],sort_keys=True)
                for r in controls})!=1:
            raise ValueError('Baseline and observation-only resident sets differ')
    summary=prefill_gate.summarize(rows,cases)
    if summary!=json.loads((remote/'summary.json').read_text()):
        raise ValueError('Recomputed summary mismatch')
    diagnostics=[json.loads(l) for l in (remote/'diagnostic-requests.jsonl').read_text().splitlines()]
    expected={(p,c['name']) for p in prefill_gate.PHASES if p.endswith('0') for c in cases}
    if len(diagnostics)!=8 or {(r['phase'],r['case']) for r in diagnostics}!=expected:
        raise ValueError('Incomplete independent route diagnostics')
    for row in diagnostics:
        verify_request(row)
        peers=[r for r in rows if r['phase']==row['phase'] and r['case']==row['case'] and r['kind']=='formal']
        if not all(row['output_ids']==r['output_ids'] for r in peers):
            raise ValueError('Route diagnostic history differs from timed formal requests')
    resumed=None
    if (remote/'resume-checkpoint.json').exists():
        resumed=json.loads((remote/'resume-checkpoint.json').read_text())
        for name in resumed['copied_files']:
            if hashlib.sha256((remote/name).read_bytes()).hexdigest()!=resumed['source_sha256'][name]:
                raise ValueError('Reused evidence differs from the verified predecessor: '+name)
        for name,expected in resumed['derived_sha256'].items():
            lines=[line for line in (remote/name).read_text().splitlines()
                   if json.loads(line)['phase'] in resumed['reused_phases']]
            if hashlib.sha256(('\n'.join(lines)+'\n').encode()).hexdigest()!=expected:
                raise ValueError('Reused request history differs from the checkpoint: '+name)
    result=dict(passed=True,summary=summary,verified_evidence_files=len(manifest),
                verified_sources=len(source),performance_output_ids=sum(len(r['output_ids']) for r in rows),
                independently_verified_loads=len(prefill_gate.PHASES),
                diagnostic_requests=len(diagnostics),quality_accepted=False,
                reused_phases=resumed['reused_phases'] if resumed else [],
                reused_formal_requests=resumed['reused_formal_requests'] if resumed else 0,
                scope='Local raw evidence verification; no fresh remote-state audit')
    (run/'reviewed-results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    value=verify(Path(sys.argv[1]))
    print(json.dumps(value,indent=2))

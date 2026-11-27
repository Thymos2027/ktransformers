"""Validate direct reuse without changing placement, graph addresses or outputs."""
import json
import statistics

import ablation_gate as previous

PHASES = ('a0','f0','r0','r1','f1','a1')
MODES = dict(a='off',f='fixed',r='fixed')
capacity = previous.capacity
validate_request = previous.validate_request


def startup(log,phase):
    result = previous.startup(log, ('f'+phase[-1]) if phase.startswith('r') else phase)
    if result['config'].get('KT_PREFILL_REUSE') != str(int(phase.startswith('r'))):
        raise RuntimeError('Resolved reuse switch differs from the arm')
    return result


def audit_request(delta,phase,prompt_tokens,audit,kind):
    mapped = ('f'+phase[-1]) if phase.startswith('r') else phase
    result = previous.audit_request(delta,mapped,prompt_tokens,audit,
                                    'warmup' if kind=='weight_check' else kind)
    reuse = phase.startswith('r')
    if (audit['prefill_reuse']!=reuse or not audit['captured_addresses_stable']
            or audit['reused_layers']!=(list(range(43)) if reuse else [])):
        raise RuntimeError('Incomplete reuse or unstable captured addresses')
    if reuse and (audit['expert_h2d_bytes'] or audit['fixed_transfer_bytes'] or audit['cache_hits']):
        raise RuntimeError('Reuse performed an end-prefill prepared-expert upload')
    if kind=='weight_check' and phase[0] in ('f','r'):
        check=audit['weight_check']
        if not check or not check['passed'] or check['experts']!=43*32 or check['bytes']!=43*32*25182208:
            raise RuntimeError('Full resident physical-byte verification did not pass')
    elif audit['weight_check'] is not None:
        raise RuntimeError('Diagnostic weight reads leaked into performance timing')
    if audit['cache_misses'] or audit['promotions'] or result['updates']:
        raise RuntimeError('This experiment cannot perform cold preparation or online promotion')
    return result


def check_output(row,reference):
    key = 'a0' if row['phase'].startswith('a') else 'f0'
    expected = reference['profiles'][str(row['usage']['prompt_tokens'])][key]
    expected = expected[:row['usage']['completion_tokens']]
    if row['output_ids']!=expected:
        raise RuntimeError('Output IDs differ from the frozen same-placement reference')


def summarize(rows,cases):
    expected={(p,c['name'],i) for p in PHASES for c in cases for i in range(4)}
    if len(rows)!=len(expected) or {(r['phase'],r['case'],r['iteration']) for r in rows}!=expected:
        raise RuntimeError('Incomplete six-load performance matrix')
    groups=[]
    for p in PHASES:
        for c in cases:
            selected=[r for r in rows if r['phase']==p and r['case']==c['name'] and r['kind']=='formal']
            for row in selected:
                validate_request(row,c['prompt_tokens'])
                if not row['ablation_audit']['passed']:
                    raise RuntimeError('Unverified performance request')
            groups.append(dict(phase=p,case=c['name'],metrics={k:statistics.median(r[k] for r in selected)
                for k in ('ttft_seconds','server_prefill_seconds','tpot_ms','decode_tokens_per_second','total_seconds')},
                expert_h2d_bytes=statistics.median(r['ablation_audit']['audit']['expert_h2d_bytes'] for r in selected)))
    return dict(groups=groups,formal_requests=36,warmup_requests=12,weight_checks_excluded=True,
                output_histories_verified=True,quality_accepted=False,shared_host=True,
                interpretation='Same-prompt fixed-set placement held constant; isolate weight fill path')

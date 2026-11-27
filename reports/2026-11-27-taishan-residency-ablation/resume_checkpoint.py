"""Reuse only complete independent loads after a verified observer interruption."""
import hashlib
import json
from pathlib import Path
import re
import shutil

from cleanup_policy import is_clean
import prefill_gate as gate

IDENTICAL_FILES=('launch.sh','workload.py','prepare_candidate.py','kt_ablation.py',
    'base_residency.py','residency_policy.py','runtime_support.py','tp_runtime.py',
    'base_runtime.py','prefill_gate.py','prior_gate.py','hardware_gate.py',
    'kernel_probe.py','environment_probe.py','probe_contract.py','thermal_policy.py',
    'transport_policy.py','cleanup_policy.py','requests.json','frozen-workloads.json',
    'placement-plan.json','weight-reference.json')


def require(value,message):
    if not value:raise ValueError('Checkpoint rejected: '+message)


def read(root,name):return json.loads((root/name).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def completed_prefix(completed, phases=gate.PHASES):
    prefix=[]
    for phase in phases:
        if phase not in completed:break
        prefix.append(phase)
    require(set(completed)==set(prefix),'completed loads are not a contiguous prefix')
    require(0<len(prefix)<len(phases),'expected a partially completed matrix')
    return prefix


def environment(root):
    values=re.findall(r'KT environment: (\{[^\n]+\})',(root/'logs/environment.log').read_text())
    require(len(values)==1,'missing native environment identity')
    return json.loads(values[0])


def validate(source,target):
    source,target=Path(source).resolve(),Path(target).resolve()
    require(source!=target,'source and target must differ')
    status=read(source,'status.json')
    require(status['phase'] in ('failed','aborted_thermal_or_telemetry') and status['cleanup_verified'],
            'predecessor must be a cleaned-up interrupted run')
    require(read(source,'cleanup.json')['passed'] and is_clean(read(source,'cleanup.json')),
            'predecessor devices/port/containers did not clean up')
    manifest=read(source,'artifact-manifest.json')
    for name,expected in manifest.items():
        require(digest(source/name)==expected,'source evidence changed: '+name)
    for name in IDENTICAL_FILES:
        require(digest(source/name)==digest(target/name),'input or execution source changed: '+name)
    for name in ('benchmark-config.json','candidate.json','weight-preflight.json'):
        require(read(source,name)==read(target,name),'runtime identity changed: '+name)
    require(read(source,'source.json')['base_commit']==read(target,'source.json')['base_commit'],
            'SGLang base changed')
    require(environment(source)==environment(target),'native runtime environment changed')
    expected_source=read(source,'candidate.json')['after']
    for root in (source,target):
        require({name:digest(root/'sglang'/name) for name in expected_source}==expected_source,
                'actual deployed SGLang source changed')
        require(read(root,'residency-hardware-gate.json')['passed'], 'physical copy gate missing')
    complete=[p for p in gate.PHASES if (source/(p+'-complete.json')).is_file()
              and read(source,p+'-complete.json')['passed']]
    phases=completed_prefix(complete)
    frozen=read(source,'frozen-workloads.json')
    cases={c['name']:c for c in frozen['prefill'] if c['prompt_tokens'] in (1024,4096)}
    raw=(source/'requests.jsonl').read_text().splitlines()
    selected=[(json.loads(line),line) for line in raw if json.loads(line)['phase'] in phases]
    rows=[r for r,_ in selected]
    expected={(p,c,i) for p in phases for c in cases for i in range(4)}
    require(len(rows)==len(expected) and {(r['phase'],r['case'],r['iteration']) for r in rows}==expected,
            'incomplete or duplicated retained requests')
    copied=set()
    for p in phases:
        log=(source/'logs'/f'{p}.log').read_text(errors='replace').partition('SIGTERM received.')[0]
        require(gate.startup(log,p)==read(source,p+'-startup-audit.json'),'startup audit differs: '+p)
        require(gate.capacity(log,read(source,p+'-server-info.json'))==read(source,p+'-capacity-audit.json'),
                'KV capacity audit differs: '+p)
        cleanup=read(source,p+'-cleanup.json')
        require(cleanup['passed'] and is_clean(cleanup),'load cleanup was incomplete: '+p)
        copied.update(str(x.relative_to(source)) for x in source.glob(p+'-*') if x.is_file())
        copied.add('logs/'+p+'.log')
    for row in rows:
        require(row['kind']==('warmup' if row['iteration']==0 else 'formal'),'request kind changed')
        checked=gate.validate_request(row,cases[row['case']]['prompt_tokens'])
        require(checked['window_tpot_ms']==row['window_tpot_ms'],'timing differs from raw events')
        require(row['payload']['input_ids']==cases[row['case']]['token_ids'],'frozen input changed')
        require(row['ablation_audit']['passed'],'request execution was not verified')
        audit=read(source,row['audit_file'])
        require(audit==row['ablation_audit']['audit'],'request audit changed')
        require(row['kind']=='warmup' or audit['cache_misses']==0,'formal cold preparation')
        copied.add(row['audit_file'])
    derived={'requests.jsonl':'\n'.join(line for _,line in selected)+'\n'}
    diagnostic=[]
    for name in ('diagnostic-requests.jsonl','functional-observations.jsonl','flush-requests.jsonl'):
        lines=[line for line in (source/name).read_text().splitlines() if json.loads(line)['phase'] in phases]
        derived[name]='\n'.join(lines)+'\n'
        if name=='diagnostic-requests.jsonl':diagnostic=[json.loads(line) for line in lines]
    expected_diagnostics={(p,c) for p in phases if p.endswith('0') for c in cases}
    require(len(diagnostic)==len(expected_diagnostics) and
            {(r['phase'],r['case']) for r in diagnostic}==expected_diagnostics,'missing route diagnostics')
    for row in diagnostic:
        gate.validate_request(row,cases[row['case']]['prompt_tokens'])
        peers=[r for r in rows if r['phase']==row['phase'] and r['case']==row['case'] and r['kind']=='formal']
        require(all(r['output_ids']==row['output_ids'] for r in peers),'diagnostic histories differ')
        require(read(source,row['audit_file'])==row['ablation_audit']['audit'],'diagnostic audit changed')
        copied.add(row['audit_file'])
    checked=set(copied)|set(IDENTICAL_FILES)|set(derived)|{
        'artifact-manifest.json','benchmark-config.json','candidate.json','weight-preflight.json',
        'source.json','status.json','cleanup.json','logs/environment.log',
        'residency-hardware-gate.json','deployed-source-sha256.json','commands.jsonl'}
    return dict(source_root=str(source),reused_phases=phases,
        fresh_phases=[p for p in gate.PHASES if p not in phases],
        reused_formal_requests=sum(r['kind']=='formal' for r in rows),
        reused_warmup_requests=sum(r['kind']=='warmup' for r in rows),
        excluded_partial_requests=len(raw)-len(rows),
        copied_files=sorted(copied),derived_files=derived,
        source_sha256={name:digest(source/name) for name in sorted(checked)},
        comparison_limit=f'{len(phases)} complete loads precede an observer interruption; partial loads are excluded and repeated.')


def copy_verified(record,target):
    source,target=Path(record['source_root']),Path(target)
    for name,expected in record['source_sha256'].items():
        require(digest(source/name)==expected,'source changed after validation: '+name)
    for name in record['copied_files']:
        destination=(target/name).resolve();destination.relative_to(target.resolve())
        require(not destination.exists(),'target artifact already exists: '+name)
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/name,destination)
        require(digest(destination)==record['source_sha256'][name],'copied evidence differs: '+name)
    derived=record.pop('derived_files')
    for name,data in derived.items():
        destination=target/name
        require(not destination.exists(),'target dataset already exists: '+name)
        destination.write_text(data,encoding='utf-8')
    record['derived_sha256']={name:digest(target/name) for name in derived}
    (target/'resume-checkpoint.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')

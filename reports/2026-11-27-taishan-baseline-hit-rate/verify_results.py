"""Independently recount saved routes and optionally refresh read-only remote evidence."""
import argparse
import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh_remote(run):
    launch = json.loads((run/'launch.json').read_text(encoding='utf-8'))
    remote = launch['remote']
    # Read-only SSH: inspect this run, hash its immutable files, and read device state.
    code = '''import datetime as dt,hashlib,json,subprocess
from pathlib import Path
root=Path(REMOTE_ROOT)
def command(args):
 r=subprocess.run(args,capture_output=True,text=True,timeout=25)
 if r.returncode: raise RuntimeError(str(args)+': '+r.stderr)
 return r.stdout.strip()
manifest=json.loads((root/'artifact-manifest.json').read_text())
candidate=json.loads((root/'candidate.json').read_text())
names=[root.name+'-'+p for p in ('environment','baseline')]
states={name:json.loads(command(['sudo','-n','docker','inspect','-f','{{json .State}}',name])) for name in names}
events=command(['sudo','-n','docker','events','--since','2026-11-27T10:05:30+08:00','--until','2026-11-27T10:06:45+08:00','--filter','container='+names[-1],'--format','{{json .}}'])
print(json.dumps(dict(at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
 hashes={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in manifest},
 source_hashes={n:hashlib.sha256((root/'sglang'/n).read_bytes()).hexdigest() for n in candidate['after']},
 states=states,npu_smi=command(['npu-smi','info']),
 original_running=command(['sudo','-n','docker','inspect','-f','{{.State.Running}}','dsv4-kt-20261104']),
 running_containers=command(['sudo','-n','docker','ps','--format','{{.Names}}']).splitlines(),
 port_listeners=command(['ss','-ltnp','sport = :18082']),
 events=[json.loads(line) for line in events.splitlines()])))
'''.replace('REMOTE_ROOT', repr(remote))
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                             'taishan', 'python3 -c '+shlex.quote(code)],
                            capture_output=True, text=True, encoding='utf-8', timeout=90)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    snapshot = json.loads(result.stdout)
    (run/'remote-review-snapshot.json').write_text(json.dumps(snapshot, indent=2)+'\n', encoding='utf-8')
    return snapshot


def verify(run, snapshot):
    root = run/'remote'
    manifest = json.loads((root/'artifact-manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        if sha(root/name) != expected or snapshot['hashes'].get(name) != expected:
            raise ValueError('Local/remote artifact identity mismatch: '+name)
    candidate = json.loads((root/'candidate.json').read_text(encoding='utf-8'))
    if snapshot['source_hashes'] != candidate['after']:
        raise ValueError('Deployed source identity mismatch')
    rows = [json.loads(line) for line in (root/'requests.jsonl').read_text(encoding='utf-8').splitlines()]
    expected_matrix = {(case, i) for case in ('prefill_1024', 'prefill_4096') for i in range(4)}
    if len(rows) != 8 or {(r['case'], r['iteration']) for r in rows} != expected_matrix:
        raise ValueError('Missing or duplicate diagnostic requests')
    references = json.loads((root/'reference-output-ids.json').read_text(encoding='utf-8'))
    checked = []
    for row in rows:
        path = root/row['route_trace']
        if sha(path) != row['route_trace_sha256']:
            raise ValueError('Route trace SHA mismatch')
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            trace = json.load(stream)
        output = row['output_ids']
        inputs = trace['decode_input_ids']
        routes, residents = trace['layer_routes'], trace['resident_experts']
        if (len(output) != 1000 or inputs != output or not row['done'] or
                row['finish_reason'] != 'length' or row['content_anomaly'] or
                output != references[row['case']] or not trace['fixed_resident_set_verified'] or
                len(routes) != 43 or len(residents) != 43):
            raise ValueError('Output/history/trace identity mismatch')
        counts = [0]*43
        first_992 = first_32 = 0
        for layer, steps in enumerate(routes):
            mask = set(residents[layer])
            if len(mask) != 32 or len(steps) != 1000:
                raise ValueError('Unexpected resident or scheduled step count')
            for step, ids in enumerate(steps):
                if len(ids) != 6 or any(type(e) is not int or not 0 <= e < 256 for e in ids):
                    raise ValueError('Invalid routed expert ID')
                if step < 999:
                    hits = sum(e in mask for e in ids)
                    counts[layer] += hits
                    if step < 992:
                        first_992 += hits
                    if step < 32:
                        first_32 += hits
        audit = row['route_audit']
        if (audit['full_decode']['layer_hits'] != counts or
                audit['full_decode']['hits'] != sum(counts) or
                audit['full_decode']['choices'] != 999*43*6 or
                audit['windows']['1-992']['hits'] != first_992 or
                audit['windows']['1-32']['hits'] != first_32):
            raise ValueError('Saved route counters disagree with independent recount')
        checked.append(dict(case=row['case'], kind=row['kind'], hits=sum(counts),
            choices=999*43*6, hit_rate=sum(counts)/(999*43*6),
            first_992_hits=first_992, first_992_choices=992*43*6,
            first_992_hit_rate=first_992/(992*43*6), first_32_hits=first_32,
            scheduled_steps=1000, counted_steps=999, extra_step_excluded=True))
    groups = []
    summary = json.loads((root/'summary.json').read_text(encoding='utf-8'))
    for case in ('prefill_1024', 'prefill_4096'):
        selected = [r for r in checked if r['case'] == case and r['kind'] == 'formal']
        hits, choices = sum(r['hits'] for r in selected), sum(r['choices'] for r in selected)
        saved = next(g for g in summary['groups'] if g['case'] == case)
        if (saved['hits'], saved['choices']) != (hits, choices):
            raise ValueError('Summary mismatch')
        groups.append(dict(case=case, formal_requests=len(selected), hit_rate=hits/choices,
            hits=hits, choices=choices, first_992_hit_rate=selected[0]['first_992_hit_rate'],
            all_output_ids_match_previous_baseline=True))
    cleanup = (all(s['Status']=='exited' and s['Running'] is False and s['Pid']==0
                   and not s['Dead'] and not s['OOMKilled'] for s in snapshot['states'].values())
               and 'No running processes found in NPU 2' in snapshot['npu_smi']
               and len(snapshot['port_listeners'].splitlines()) == 1
               and snapshot['original_running']=='false')
    result = dict(data_verified=True, artifact_files_verified=len(manifest), source_files_verified=len(candidate['after']),
        formal_requests=6, warmup_requests=2, counted_expert_choices=sum(r['choices'] for r in checked),
        groups=groups, current_cleanup_verified=cleanup,
        historical_run_phase=json.loads((root/'status.json').read_text(encoding='utf-8'))['phase'],
        original_cleanup_failure_preserved=True, remote_review_at=snapshot['at'],
        performance_accepted=False, requests=checked)
    (run/'reviewed-results.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--refresh-remote', action='store_true')
    args = parser.parse_args()
    snapshot = (refresh_remote(args.run) if args.refresh_remote else
                json.loads((args.run/'remote-review-snapshot.json').read_text(encoding='utf-8')))
    result = verify(args.run, snapshot)
    print(json.dumps({k:v for k,v in result.items() if k!='requests'}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['current_cleanup_verified'] else 1)

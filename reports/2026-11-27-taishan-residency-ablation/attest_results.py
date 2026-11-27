"""Fresh read-only remote identity and cleanup checks after local evidence review."""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from ssh_transport import ssh


def attest(run):
    remote=json.loads((run/'status.json').read_text(encoding='utf-8'))['remote']
    code='''import datetime,hashlib,json,socket,subprocess
from pathlib import Path
r=Path(REMOTE)
def execute(args):
 p=subprocess.run(args,text=True,capture_output=True,check=True,timeout=30)
 return p.stdout.strip()
manifest=json.loads((r/'artifact-manifest.json').read_text())
bad=[]
for name,expected in manifest.items():
 p=r/name
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:bad.append(name)
expected_source=json.loads((r/'candidate.json').read_text())['after']
actual_source={name:hashlib.sha256((r/'sglang'/name).read_bytes()).hexdigest() for name in expected_source}
running=execute(['sudo','-n','docker','ps','--format','{{.Names}}']).splitlines()
original=execute(['sudo','-n','docker','inspect','-f','{{.State.Running}}','dsv4-kt-20261104'])
npu=execute(['npu-smi','info'])
with socket.socket() as s:
 s.settimeout(1)
 port_open=s.connect_ex(('127.0.0.1',18082))==0
status=json.loads((r/'status.json').read_text())
own_running=[n for n in running if n.startswith(r.name+'-')]
commands=[json.loads(line) for line in (r/'commands.jsonl').read_text().splitlines()]
stop_targets=sorted({x['args'][-1] for x in commands if x['args'][:4]==['sudo','-n','docker','stop']})
foreign_stops=[n for n in stop_targets if not n.startswith(r.name+'-')]
value=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),remote=str(r),
 terminal_status=status,verified_evidence_files=len(manifest),mismatched_evidence_files=bad,
 artifact_manifest_sha256=hashlib.sha256((r/'artifact-manifest.json').read_bytes()).hexdigest(),
 commands_sha256=hashlib.sha256((r/'commands.jsonl').read_bytes()).hexdigest(),
 controller_docker_stop_targets=stop_targets,non_owned_docker_stop_targets=foreign_stops,
 expected_source=expected_source,actual_source=actual_source,source_match=actual_source==expected_source,
 running_containers=running,own_running_containers=own_running,original_running=original,
 npu_smi=npu,npu2_idle='No running processes found in NPU 2' in npu,port18082_open=port_open)
value['passed']=(not bad and value['source_match'] and status['phase']=='complete'
 and status['cleanup_verified'] and not own_running and original=='false'
 and value['npu2_idle'] and not port_open and not foreign_stops)
print(json.dumps(value))
'''.replace('REMOTE',repr(remote))
    value=json.loads(ssh('taishan','python3 -c '+shlex.quote(code),timeout=50))
    local_manifest=run/'remote'/'artifact-manifest.json'
    if value['artifact_manifest_sha256']!=hashlib.sha256(local_manifest.read_bytes()).hexdigest():
        value['passed']=False
        value['local_remote_manifest_mismatch']=True
    if value['commands_sha256']!=hashlib.sha256((run/'remote'/'commands.jsonl').read_bytes()).hexdigest():
        value['passed']=False
        value['local_remote_commands_mismatch']=True
    (run/'remote-review-snapshot.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    if not value['passed']:
        raise ValueError('Fresh remote review failed; inspect remote-review-snapshot.json')
    return value


if __name__=='__main__':
    value=attest(Path(sys.argv[1]))
    print(json.dumps({k:v for k,v in value.items() if k not in ('npu_smi','expected_source','actual_source')},indent=2))

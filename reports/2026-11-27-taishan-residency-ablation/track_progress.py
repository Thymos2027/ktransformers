"""Read-only progress snapshots while the user explicitly requests continuous tracking."""
import json
from pathlib import Path
import shlex
import sys
import time

from ssh_transport import ssh


def snapshot(run):
    local=json.loads((run/'status.json').read_text(encoding='utf-8'))
    remote=local['remote']
    code='''import json
from pathlib import Path
r=Path(REMOTE)
p=r/'status.json'
s=json.loads(p.read_text()) if p.exists() else {'phase':'uploading'}
v={'remote_status':s}
for name in ('requests.jsonl','diagnostic-requests.jsonl'):
 p=r/name
 rows=[json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
 v[name]={'count':len(rows),'last':({k:rows[-1].get(k) for k in ('phase','case','kind','iteration','tpot_ms','evaluation_257_1000_tpot_ms')} if rows else None)}
phase=s.get('phase_id','environment')
p=r/'logs'/(phase+'.log')
if p.exists():
 lines=p.read_text(errors='replace').splitlines()
 v['log_tail']=[l[-500:] for l in lines[-5:]]
p=r/'failure.json'
if p.exists():v['failure']=json.loads(p.read_text())
print(json.dumps(v))
'''.replace('REMOTE',repr(remote))
    value=json.loads(ssh('taishan','python3 -c '+shlex.quote(code),timeout=15))
    value['local_phase']=local['phase']
    return value


if __name__=='__main__':
    run=Path(sys.argv[1])
    while True:
        try:
            value=snapshot(run)
            (run/'tracking-latest.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
            print(json.dumps(value),flush=True)
            if value['local_phase'] in ('failed','complete','aborted_thermal_or_telemetry'):
                break
        except Exception as exc:
            print(json.dumps({'tracking_error':str(exc)}),flush=True)
        time.sleep(30)

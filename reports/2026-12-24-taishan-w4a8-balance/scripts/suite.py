import json, os, re, signal, socket, subprocess as sp, sys, time
from pathlib import Path
from urllib.request import urlopen

root = Path.cwd()
docker = ['sudo', '-n', 'docker']
speed = '/data/deploy/dsv4-w4a8-speed-20261221'
mounts = [f'{p}:{p}:ro' for p in ('/usr/local/Ascend/driver','/usr/local/Ascend/firmware','/usr/local/dcmi','/usr/local/sbin/npu-smi')]
mounts += ['/data/llm:/models:ro', '/data/deploy/dsv4-20261104:/workspace:ro',
           '/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python:/opt/pypkg/kt_kernel:ro',
           f'{speed}/cut4:/opt/cut4:ro', f'{speed}:/opt/w4a8_src:ro', f'{root}:/experiment']
ends = [(1,80),(2,160)]
plan = [('split', *pair) for pair in ends] + [('gmm',1,0)]
plan += [('natural', tp, k*tp) for tp in (1,2) for k in (80,72,64,48,32)]
plan += [('batch', *pair) for pair in ends]
done = []
arm = None
cid = None

def status(phase, **kwargs):
    data = dict(pid=os.getpid(), time=time.strftime('%F %T %Z'), arm=arm, phase=phase,
                container=cid, completed=list(done), total=len(plan), **kwargs)
    print(json.dumps(data), flush=True)
    Path('status.tmp').write_text(json.dumps(data, indent=2))
    Path('status.tmp').replace('status.json')

def command(*args):
    return sp.check_output(docker+list(args), text=True, timeout=100).strip()

def guard(idle=False):
    smi = sp.check_output(['npu-smi','info'], text=True, timeout=15)
    stats = {}
    for idx, power, temp, used in re.findall(r'\|\s*(2|5)\s+910B4-1\s+\|\s+OK\s+\|\s+([\d.]+)\s+(\d+)[^\n]*\n[^\n]*?\s(\d+)\s*/\s*65536', smi):
        stats[idx] = dict(temp=int(temp), power=float(power), hbm=int(used))
    with open('thermal.jsonl','a') as f:
        print(json.dumps(dict(time=time.time(), arm=arm, stats=stats)), file=f)
    if len(stats) != 2 or max(x['temp'] for x in stats.values()) >= 88:
        raise RuntimeError(('health/temperature',stats))
    if idle and not all(f'No running processes found in NPU {idx}' in smi for idx in stats):
        raise RuntimeError('other NPU workload present')

def wait_ready():
    deadline = time.monotonic()+2700
    while time.monotonic()<deadline:
        guard()
        if command('inspect','-f','{{.State.Running}}',cid) != 'true':
            raise RuntimeError('container exited during startup')
        try:
            with urlopen('http://127.0.0.1:18089/health', timeout=5) as resp:
                if resp.status==200:
                    return
        except OSError:
            pass
        time.sleep(5)
    raise TimeoutError('startup')

def measure(mode, tp, k, logfile):
    if mode == 'gmm':
        status('microbenchmark')
        for _ in range(180):
            guard()
            if command('inspect','-f','{{.State.Running}}',cid) != 'true':
                out = command('logs',cid)
                rows = [json.loads(s.split('GMM_RESULT ')[1]) for s in out.splitlines() if 'GMM_RESULT ' in s]
                if command('inspect','-f','{{.State.ExitCode}}',cid) != '0' or len(rows)!=216:
                    raise RuntimeError(('gmm',len(rows)))
                Path('logs/gmm.json').write_text(json.dumps(rows,indent=2))
                return
            time.sleep(5)
        raise TimeoutError(arm)
    wait_ready()
    status('measuring')
    proc = sp.Popen([sys.executable,'-u','scripts/bench.py',arm,str(tp),str(k),mode])
    limit = time.monotonic() + 10800
    try:
        while proc.poll() is None:
            guard()
            if time.monotonic()>limit:
                raise TimeoutError(arm)
            time.sleep(5)
        if proc.returncode:
            raise RuntimeError(f'benchmark exited {proc.returncode}')
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

def run(mode, tp, k):
    global arm, cid
    arm = 'gmm' if mode == 'gmm' else f'{mode}_tp{tp}_k{k}'
    status('preflight')
    guard(True)
    for port in [18089,29509]:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            s.bind(('127.0.0.1',port))
    devices = ['davinci2','davinci_manager','devmm_svm','hisi_hdc'] + (['davinci5'] if tp == 2 else [])
    args = ['run','-d','--init','--name','dsv4-1224-'+arm,'--privileged','--network','host','--shm-size','64g']
    args.extend('--device=/dev/'+d for d in devices)
    for m in mounts:
        args.extend(['-v',m])
    for x in [f'TP={tp}',f'K={k}',f'TAG={arm}','PORT=18089',f'FORCED={int(mode in ("split","batch"))}']:
        args.extend(['-e',x])
    args.extend(['--entrypoint','/bin/bash','dsv4-tp2-trial:20261111-kv-cap','/experiment/scripts/launch.sh'])
    logfile = Path('logs',arm+'.log')
    with logfile.open('xb') as f:
        cid = command(*args)
        follower = None
        try:
            status('starting')
            follower = sp.Popen(docker+['logs','-f',cid],stdout=f,stderr=sp.STDOUT)
            measure(mode,tp,k,logfile)
        finally:
            status('cleanup')
            try:
                command('stop','--timeout','45',cid)
            finally:
                command('rm','-f',cid)
                cid = None
                for p in ('split_cfg.json','prof_arm.json','probe.json','coalesce_cfg.json'):
                    Path(p).unlink(missing_ok=True)
                if follower:
                    follower.wait(timeout=30)
    done.append(arm)
    status('validated')
    time.sleep(6)

def abort(*_):
    raise InterruptedError('termination requested')

def resume_failed():
    """Archive one interrupted arm. Require a clean shutdown before reusing the run."""
    previous = json.loads(Path('status.json').read_text())
    sequence = ['gmm' if mode == 'gmm' else f'{mode}_tp{tp}_k{k}' for mode,tp,k in plan]
    n = len(previous['completed'])
    if (previous['phase'] != 'failed' or previous['container'] is not None
            or Path('/proc', str(previous['pid'])).exists()
            or previous['completed'] != sequence[:n] or n >= len(sequence)
            or previous['arm'] != sequence[n]
            or json.loads(Path('plan.json').read_text()) != [list(item) for item in plan]):
        raise RuntimeError('No matching stopped, failed arm to resume')
    guard(True)
    failed = sequence[n]
    archive = Path('attempts', 'pid' + str(previous['pid']))
    archive.mkdir(parents=True, exist_ok=False)
    for name in ('status.json','plan.json','stdout.log','stderr.log','thermal.jsonl','point.json','inputs.sha256'):
        p = Path(name)
        if p.exists():
            (archive/name).write_bytes(p.read_bytes())
    for ext in ('.log','.jsonl','.json','.smoke.jsonl'):
        p = Path('logs', failed + ext)
        if p.exists():
            p.rename(archive/p.name)
    # Keep older raw traces and distinguish repeated probes and captures by tag.
    os.environ['BALANCE_RETRY'] = '_r' + str(os.getpid())
    done.extend(sequence[:n])
    print('RESUMING',failed,'after',previous['pid'],flush=True)

signal.signal(signal.SIGTERM,abort)
if sys.argv[1:] == ['--resume']:
    resume_failed()
elif sys.argv[1:] or Path('status.json').exists():
    raise RuntimeError('Use --resume only after resolving a failed arm')
Path('plan.json').write_text(json.dumps(plan,indent=2))
try:
    for item in plan[len(done):]:
        run(*item)
    status('complete')
except BaseException as exc:
    status('failed',error=repr(exc))
    raise

from pathlib import Path
import sys, importlib.util

here = Path(__file__).resolve().parent
source = here.parent / "2026-11-26-taishan-tutorial-benchmark"
spec = importlib.util.spec_from_file_location("tutorial",source/"run_guarded.py")
tutorial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tutorial)
guard = tutorial.guard
def cooling_sample():
    import datetime as dt
    import json
    value=json.loads(guard.COOLING_STATUS.read_text(encoding="utf-8"))
    sample=value["sample"]
    sampled=dt.datetime.fromisoformat(sample["timestamp_utc"])
    age=(dt.datetime.now(dt.timezone.utc)-sampled).total_seconds()
    if not (value["status"]=="running" and value["sample_valid"] and 0<=age<30
            and value["controls_workloads"] is False and value["full_at_c"]==75
            and value["immediate_full_at_c"]==80 and value["step_10000_at_c"]==70
            and value["policy"]=="constant_rpm_with_thermal_override"
            and sample["fans_rpm"] and min(sample["fans_rpm"].values())>=4500):
        raise RuntimeError(f"Invalid cooling status or sample age {age:.1f}s")
    return value,dict(at=guard.helpers.now(),cards=sample["npus"],fans=sample["fans_rpm"],
        sampled_at=sampled.timestamp(),cooling_pid=value["pid"],
        fan_target=value["effective_target_rpm"],thermal_policy=guard.POLICY)

guard.cooling_sample=cooling_sample
guard.HERE = here
guard.PHASES = ('environment','table12','fourpool')
for name in guard.BUNDLE:
    guard.SOURCES.setdefault(name,source/name)
guard.SOURCES['experiment-plan.md']=here/'experiment-plan.md'

def edit(name, pairs):
    text=(source/name).read_text(encoding='utf-8')
    for before, after in pairs:
        if text.count(before)!=1:
            raise ValueError((name,before))
        text=text.replace(before,after)
    path=here/'bundle'/name
    path.parent.mkdir(exist_ok=True)
    path.write_text(text,encoding='utf-8',newline='\n')
    guard.SOURCES[name]=path

edit('launch.sh',[
    ('  table12) ;;','  table12) pools=1; threads=32 ;;\n  fourpool) pools=4; threads=96 ;;'),
    ('--kt-threadpool-count 1 --kt-cpuinfer 32','--kt-threadpool-count "$pools" --kt-cpuinfer "$threads"')])
edit('tutorial_gate.py',[
    ("('table12','table19'", "('fourpool','table12','table19'"),
    ("'kt_cpuinfer=32','kt_threadpool_count=1'", """f"kt_cpuinfer={96 if phase=='fourpool' else 32}",f"kt_threadpool_count={4 if phase=='fourpool' else 1}" """)])
edit('benchmark.py',[
    ("{'table12': (130,1000,4000,8000), 'table19': (16000,), 'table39': (32000,)}",
     "{'table12': (1000,4000), 'fourpool': (1000,4000)}"),
    ('if count != len(ids)', 'if count != {1000:801,4000:3944}[target] or count != len(ids)'),
    ('warmup-{case', 'warmup-{case[\'phase\']}-{case')])
edit('remote_controller.py',[
    ("'--cpuset-cpus','0-39'", "'--cpuset-cpus',('0-127' if phase=='fourpool' else '0-31')"),
    ("cpu_threads=32,threadpools=1,cpuset='0-39'", "layouts={'table12':[32,1,'0-31'],'fourpool':[96,4,'0-127']}"),
    ("if 'No running processes found in NPU 2' not in raw or port_open()", "if any(f'No running processes found in NPU {i}' not in raw for i in (2,5)) or port_open()"),
    ("    core.atomic(core.ROOT/(name+'-resources.json')",'''    phase=name.split('-')[0]
    placement={}
    if phase in benchmark.PHASES:
        pids=core.docker('top',core.NAMES[phase],'-eo','pid,rss').splitlines()[1:]
        pid=max((tuple(map(int,row.split())) for row in pids), key=lambda x:x[1])[0]
        placement['pid']=pid
        placement['numastat']=core.run(['sudo','-n','numastat','-p',str(pid)])
        placement['threads']=core.run(['sudo','-n','ps','-T','-p',str(pid),'-o','tid,psr,comm'])
        placement['allowed']=core.run(['grep','allowed_list',f'/proc/{pid}/status'])
        placement['cpuset']=core.docker('inspect','-f','{{.HostConfig.CpusetCpus}}',core.NAMES[phase]).strip()
        if placement['cpuset']!=('0-31' if phase=='table12' else '0-127'):
            raise RuntimeError('Unexpected cpuset')
    core.atomic(core.ROOT/(name+'-resources.json')'''),
    ('dict(at=core.now(),\n        raw=', 'dict(at=core.now(),placement=placement,\n        raw='),
    ('    return passed\n','''    if passed:
        for name in states:
            core.docker('rm',name)
    return passed
''')])
if __name__=='__main__' and '--prepare' not in sys.argv:
    raise SystemExit(guard.main())

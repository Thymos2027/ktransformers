"""Isolated single-NPU run. Only remove a container returned by this launch."""
import json
import os
import re
import signal
import socket
import subprocess as sp
import sys
import time
from pathlib import Path
from urllib.request import urlopen

root=Path.cwd()
run_id=root.name
logs=root/"logs"
image="dsv4-tp2-trial:20261111-kv-cap"
speed=Path("/data/deploy/dsv4-w4a8-speed-20261221")
done=[]
skipped=[]
cid=None
arm=None
mounts=[(x,x) for x in ("/usr/local/Ascend/driver","/usr/local/Ascend/firmware","/usr/local/dcmi","/usr/local/sbin/npu-smi")]
mounts += [("/data/llm","/models"),("/data/deploy/dsv4-20261104","/workspace"),
           ("/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python","/opt/pypkg/kt_kernel"),
           ("/data/deploy/hcpre-aiv-gate-20261217","/opt/cut1"),
           ("/data/deploy/rope-aiv-gate-20261217","/opt/cut2"),
           ("/data/deploy/w8a8-gemv-gate-20261217","/opt/cut3")]
for rel in ("sglang","mxfp4-kernel","w4a8_cache_tp1","cut4","kt_hcpre_aiv.py",
            "kt_rope_aiv.py","kt_w8a8_gemv.py","dsv4_routing_freq.pt"):
    mounts.append((str(speed/rel),"/experiment/"+rel))

def docker(*args):
    return sp.check_output(["sudo","-n","docker",*args],text=True,timeout=110).strip()

def state(phase,**extra):
    row=dict(run_id=run_id,pid=os.getpid(),time=time.strftime("%F %T %Z"),arm=arm,
             phase=phase,container=cid,completed=list(done),skipped=skipped,**extra)
    print(json.dumps(row),flush=True)
    Path("status.tmp").write_text(json.dumps(row,indent=2))
    Path("status.tmp").replace("status.json")

def guard(idle=False):
    smi=sp.check_output(["npu-smi","info"],text=True,timeout=15)
    stats={}
    for idx,power,temp,used in re.findall(r'\|\s*(2|5)\s+910B4-1\s+\|\s+OK\s+\|\s+([\d.]+)\s+(\d+)[^\n]*\n[^\n]*?\s(\d+)\s*/\s*65536',smi):
        stats[idx]=dict(power=float(power),temp=int(temp),hbm=int(used))
    with open("thermal.jsonl","a") as f:
        print(json.dumps(dict(time=time.time(),arm=arm,stats=stats)),file=f)
    if "2" not in stats or stats["2"]["temp"]>=88:
        raise RuntimeError(("NPU2 health/temperature",stats))
    if idle and "No running processes found in NPU 2" not in smi:
        raise RuntimeError("NPU 2 busy")
    return stats["2"]["hbm"]

def run(label,k,stream=False,mtp=False,gate=False):
    global arm,cid
    arm=f"{label}_k{k}"
    state("preflight")
    guard(True)
    for port in [18096,29516]:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            s.bind(("127.0.0.1",port))
    small=mtp or k==64 or label=="v6_compact"
    ops=int(label not in ("base","gate"))
    env=dict(TAG=arm,K_EXP=k,PORT=18096,CTX=8192 if small else 32768,
             MAX_RUNNING=1 if small else 8,GRAPH_BS="1" if small else "1 2 4 8",
             MEM_FRAC="0.94" if small else "0.90",SWA_RATIO="0.1",
             COALESCE_TARGET_BS=1,COALESCE_MS=0,KT_W4A8_SAVE_CACHE=0,
             KT_W4A8_QUANT_CHUNK=16,PREFILL_STREAM=int(stream),KT_PREFILL_W4A8_SPLIT=int(stream),
             ENABLE_OPS123=ops,ENABLE_CUT4=ops,ENABLE_MTP=int(mtp),GATE=int(gate),
             PYTHONDONTWRITEBYTECODE=1)
    args=["run","-d","--init","--name",run_id+"-"+arm,"--privileged","--network","host","--shm-size","64g"]
    for dev in ("davinci2","davinci_manager","devmm_svm","hisi_hdc"):
        args.append("--device=/dev/"+dev)
    args.extend(["-v",f"{root}:/experiment"])
    for src,dst in mounts:
        args.extend(["--mount",f"type=bind,src={src},dst={dst},readonly"])
    for key,val in env.items():
        args.extend(["-e",f"{key}={val}"])
    args.extend(["--entrypoint","/bin/bash",image,"/experiment/launch.sh"])
    (logs/(arm+".argv.json")).write_text(json.dumps(args,indent=2))
    logfile=logs/(arm+".log")
    client=follow=None
    with logfile.open("xb") as log:
        try:
            cid=docker(*args)
            state("gate" if gate else "starting")
            follow=sp.Popen(["sudo","-n","docker","logs","-f",cid],stdout=log,stderr=sp.STDOUT)
            deadline=time.monotonic()+2400
            while True:
                guard()
                if time.monotonic()>deadline: raise TimeoutError(arm)
                if docker("inspect","-f","{{.State.Running}}",cid)!="true":
                    if gate and docker("inspect","-f","{{.State.ExitCode}}",cid)=="0":
                        result=json.loads((logs/(arm+".json")).read_text())
                        assert result["k"]==k and result["e_cold"]==256-k and len(result["cases"])==3
                        break
                    raise RuntimeError("container exited, see "+str(logfile))
                if not gate:
                    try:
                        with urlopen("http://127.0.0.1:18096/health",timeout=4) as r:
                            if r.status==200: break
                    except OSError:
                        pass
                time.sleep(5)
            if not gate:
                logtext=logfile.read_text(errors="replace")
                if f"layer=42 rank=0/1 K={k} G=0 mode=ssz" not in logtext:
                    raise RuntimeError("missing W4A8 layer 42 audit")
                state("measuring")
                client=sp.Popen([sys.executable,"-u","bench.py",arm])
                end=time.monotonic()+5400
                while client.poll() is None:
                    guard()
                    if time.monotonic()>end: raise TimeoutError("measurement")
                    time.sleep(4)
                if client.returncode: raise RuntimeError("client validation failed")
                summary=json.loads((logs/(arm+".json")).read_text())
                assert summary["arm"]==arm and len(summary["formal_medians"])==2
        finally:
            if client and client.poll() is None:
                client.kill()
                client.wait()
            if cid:
                state("cleanup")
                try:
                    docker("stop","--timeout","45",cid)
                finally:
                    docker("rm","-f",cid)
                    cid=None
                if follow: follow.wait(timeout=30)
    time.sleep(5)
    guard(True)
    done.append(arm)
    state("measured_and_cleaned")
    return logfile.read_text(errors="replace")

def budget(log):
    found=re.findall(r"Load weight end.*?avail mem=([\d.]+) GB",log)
    if not found: raise RuntimeError("missing load memory data")
    return float(found[0])

def main():
    if not re.fullmatch(r"tp1-w4a8-\d{8}-\d{6}-[a-z0-9-]+",run_id) or Path("status.json").exists():
        raise RuntimeError("use a new run directory")
    logs.mkdir()
    state("checking")
    sp.run(["sha256sum","-c","inputs.sha256"],check=True)
    assert len(list((speed/"w4a8_cache_tp1").glob("layer_*_tp0of1_k72_g0_ssz_q7_*.pt")))==43
    for src,_ in mounts:
        if not Path(src).exists(): raise FileNotFoundError(src)
    Path("image-id.txt").write_text(docker("image","inspect","--format","{{.Id}}",image))
    run("base",72)
    run("ops",72)
    run("gate",72,gate=True)
    mem=budget(run("v6",72,stream=True))
    # TP2 NextN used 4.17 GiB per rank. Allow two such shards plus graph and KV headroom.
    k=72
    if mem<13.0:
        skipped.append(dict(arm="mtp_k72",reason="post-load budget",free_gb=mem))
        k=64
        run("gate",k,gate=True)
        mem=budget(run("v6",k,stream=True))
    else:
        mem=budget(run("v6_compact",k,stream=True))
    if mem>=13.0:
        run("mtp",k,stream=True,mtp=True)
    else:
        skipped.append(dict(arm=f"mtp_k{k}",reason="post-load budget",free_gb=mem))
    guard(True)
    with open("results.sha256","w") as out:
        sp.run(["sha256sum","fixed.json","thermal.jsonl","image-id.txt",*sorted(logs.iterdir())],stdout=out,check=True)
    sp.run(["sha256sum","--quiet","-c","results.sha256"],check=True)
    state("complete",cleanup_verified=True,review_required=True)

def stop(*args):
    raise InterruptedError("termination requested")

if __name__=="__main__":
    signal.signal(signal.SIGTERM,stop)
    if Path("status.json").exists(): sys.exit("existing run")
    try:
        main()
    except BaseException as e:
        state("failed",error=repr(e))
        raise

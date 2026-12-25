"""Prepare isolated run directory for the 15-min RoPE H=64 .so fix verification."""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P0 = ROOT.parent / "2026-12-24-taishan-tp1-w4a8-fullstack/runs/tp1-w4a8-20261224-163017-p0"

SUITE_SRC = '''"""Isolated 15-min TP1 RoPE .so fix verification runner."""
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

root = Path.cwd()
run_id = root.name
logs = root / "logs"
image = "dsv4-tp2-trial:20261111-kv-cap"
speed = Path("/data/deploy/dsv4-w4a8-speed-20261221")
EXPECTED_IMAGE = __EXPECTED_IMAGE__
done = []
cid = None
arm = None

mounts = [(x, x) for x in ("/usr/local/Ascend/driver", "/usr/local/Ascend/firmware", "/usr/local/dcmi", "/usr/local/sbin/npu-smi")]
mounts += [
    ("/data/llm", "/models"),
    ("/data/deploy/dsv4-20261104", "/workspace"),
    ("/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python", "/opt/pypkg/kt_kernel"),
    ("/data/deploy/hcpre-aiv-gate-20261217", "/opt/cut1"),
    ("/data/deploy/rope-aiv-gate-20261217", "/opt/cut2"),
    ("/data/deploy/w8a8-gemv-gate-20261217", "/opt/cut3"),
]
for rel in ("sglang", "mxfp4-kernel", "w4a8_cache_tp1", "cut4", "kt_hcpre_aiv.py",
            "kt_rope_aiv.py", "kt_w8a8_gemv.py", "dsv4_routing_freq.pt"):
    mounts.append((str(speed / rel), "/experiment/" + rel))


def docker(*args):
    return sp.check_output(["sudo", "-n", "docker", *args], text=True, timeout=110).strip()


def state(phase, **extra):
    row = dict(run_id=run_id, pid=os.getpid(), time=time.strftime("%F %T %Z"), arm=arm,
               phase=phase, container=cid, completed=list(done), **extra)
    print(json.dumps(row), flush=True)
    Path("status.tmp").write_text(json.dumps(row, indent=2))
    Path("status.tmp").replace("status.json")


def guard(idle=False):
    smi = sp.check_output(["npu-smi", "info"], text=True, timeout=15)
    stats = {}
    for idx, power, temp, used in re.findall(
        r"\\|\\s*(2|5)\\s+910B4-1\\s+\\|\\s+OK\\s+\\|\\s+([\\d.]+)\\s+(\\d+)[^\\n]*\\n[^\\n]*?\\s(\\d+)\\s*/\\s*65536", smi
    ):
        stats[idx] = dict(power=float(power), temp=int(temp), hbm=int(used))
    with open("thermal.jsonl", "a") as f:
        print(json.dumps(dict(time=time.time(), arm=arm, stats=stats)), file=f)
    if "2" not in stats or stats["2"]["temp"] >= 88:
        raise RuntimeError(("NPU2 health/temperature", stats))
    if idle and "No running processes found in NPU 2" not in smi:
        raise RuntimeError("NPU 2 busy")
    return stats["2"]["hbm"]


def docker_base(name):
    args = ["run", "-d", "--init", "--name", run_id + "-" + name, "--privileged", "--network", "host", "--shm-size", "64g"]
    for dev in ("davinci2", "davinci_manager", "devmm_svm", "hisi_hdc"):
        args.append("--device=/dev/" + dev)
    args.extend(["-v", f"{root}:/experiment"])
    for src, dst in mounts:
        args.extend(["--mount", f"type=bind,src={src},dst={dst},readonly"])
    return args


def run_gate():
    global arm, cid
    arm = "gate_rope_h64"
    state("preflight")
    guard(True)
    args = docker_base(arm) + [
        "-e", "ASCEND_RT_VISIBLE_DEVICES=0",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "--entrypoint", "/bin/bash", image,
        "-c", "source /workspace/dsv4.env && export SGLANG_REPO=/experiment/sglang && source ${DSV4_TOOLS}/dsv4_env.sh && python3 -B /experiment/gate_rope_h64.py /experiment/logs/gate_rope_h64.json",
    ]
    logfile = logs / (arm + ".log")
    follow = None
    with logfile.open("xb") as log:
        try:
            cid = docker(*args)
            state("gate")
            follow = sp.Popen(["sudo", "-n", "docker", "logs", "-f", cid], stdout=log, stderr=sp.STDOUT)
            deadline = time.monotonic() + 300
            while True:
                guard()
                if time.monotonic() > deadline:
                    raise TimeoutError(arm)
                if docker("inspect", "-f", "{{.State.Running}}", cid) != "true":
                    rc = docker("inspect", "-f", "{{.State.ExitCode}}", cid)
                    if rc == "0":
                        break
                    raise RuntimeError(f"gate exited {rc}, see {logfile}")
                time.sleep(2)
        finally:
            if cid:
                state("cleanup")
                try:
                    docker("stop", "--timeout", "15", cid)
                finally:
                    docker("rm", "-f", cid)
                    cid = None
                if follow:
                    follow.wait(timeout=30)
    time.sleep(3)
    guard(True)
    done.append(arm)
    state("measured_and_cleaned")


def run_arm(label, rope_so, stream=False):
    global arm, cid
    arm = label
    state("preflight")
    guard(True)
    for port in (18096, 29516):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))
    env = dict(
        TAG=arm, K_EXP=72, PORT=18096, CTX=32768, MAX_RUNNING=8, GRAPH_BS="1 2 4 8",
        MEM_FRAC="0.90", SWA_RATIO="0.1", COALESCE_TARGET_BS=1, COALESCE_MS=0,
        KT_W4A8_SAVE_CACHE=0, KT_W4A8_QUANT_CHUNK=16,
        PREFILL_STREAM=int(stream), KT_PREFILL_W4A8_SPLIT=int(stream),
        ENABLE_OPS123=1, ENABLE_CUT4=1, ENABLE_MTP=0, GATE=0,
        ROPE_FIX_SO=rope_so, PYTHONDONTWRITEBYTECODE=1,
    )
    args = docker_base(arm)
    for k, v in env.items():
        args.extend(["-e", f"{k}={v}"])
    args.extend(["--entrypoint", "/bin/bash", image, "/experiment/launch.sh"])
    logfile = logs / (arm + ".log")
    client = follow = None
    with logfile.open("xb") as log:
        try:
            cid = docker(*args)
            state("starting")
            follow = sp.Popen(["sudo", "-n", "docker", "logs", "-f", cid], stdout=log, stderr=sp.STDOUT)
            deadline = time.monotonic() + 1800
            while True:
                guard()
                if time.monotonic() > deadline:
                    raise TimeoutError(arm)
                if docker("inspect", "-f", "{{.State.Running}}", cid) != "true":
                    raise RuntimeError("container exited, see " + str(logfile))
                try:
                    with urlopen("http://127.0.0.1:18096/health", timeout=4) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(5)
            logtext = logfile.read_text(errors="replace")
            if "layer=42 rank=0/1 K=72 G=0 mode=ssz" not in logtext:
                raise RuntimeError("missing W4A8 layer 42 audit")
            state("measuring")
            client = sp.Popen([sys.executable, "-u", "verify.py", arm])
            end = time.monotonic() + 3600
            while client.poll() is None:
                guard()
                if time.monotonic() > end:
                    raise TimeoutError("measurement")
                time.sleep(4)
            if client.returncode:
                raise RuntimeError("verify.py failed")
        finally:
            if client and client.poll() is None:
                client.kill()
                client.wait()
            if cid:
                state("cleanup")
                try:
                    docker("stop", "--timeout", "45", cid)
                finally:
                    docker("rm", "-f", cid)
                    cid = None
                if follow:
                    follow.wait(timeout=30)
    time.sleep(5)
    guard(True)
    done.append(arm)
    state("measured_and_cleaned")


def main():
    if Path("status.json").exists():
        raise RuntimeError("use a new run directory")
    logs.mkdir()
    state("checking")
    sp.run(["sha256sum", "-c", "inputs.sha256"], check=True)
    img_id = docker("image", "inspect", "--format", "{{.Id}}", image)
    Path("image-id.txt").write_text(img_id)
    assert img_id == EXPECTED_IMAGE, (img_id, EXPECTED_IMAGE)
    run_gate()
    run_arm("old_full_k72", "/opt/cut2/libfused_qnorm_rope_aiv.so", stream=False)
    run_arm("fixed_full_k72", "/opt/cut2/libfused_qnorm_rope_aiv_tp2.so", stream=False)
    run_arm("fixed_v6_k72", "/opt/cut2/libfused_qnorm_rope_aiv_tp2.so", stream=True)
    guard(True)
    with open("results.sha256", "w") as out:
        sp.run(["sha256sum", "fixed.json", "thermal.jsonl", "image-id.txt", *sorted(logs.iterdir())], stdout=out, check=True)
    sp.run(["sha256sum", "--quiet", "-c", "results.sha256"], check=True)
    state("complete", cleanup_verified=True)


def stop(*args):
    raise InterruptedError("termination requested")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except BaseException as e:
        state("failed", error=repr(e))
        raise
'''


def assemble(dest: Path):
    assert re.fullmatch(r"tp1-w4a8-\d{8}-\d{6}-ropefix[a-z0-9-]*", dest.name)
    dest.mkdir(parents=True, exist_ok=False)
    expected = {}
    for manifest in ("inputs.sha256", "retrieved.sha256"):
        for line in (P0 / manifest).read_text().splitlines():
            digest, name = line.split()
            expected[name] = digest

    def source(name):
        b = (P0 / name).read_bytes()
        assert hashlib.sha256(b).hexdigest() == expected[name], name
        return b.decode("utf-8")

    def save(name, s):
        (dest / name).write_bytes(s.replace("\r\n", "\n").encode("utf-8"))

    for name in ("fixed.json", "legacy.py"):
        save(name, source(name))
    assert expected["fixed.json"] == "213fcc28b236093dc83a6bede10288b22f8b34d1b3c3417e3c56e0e519fa9ad1"

    ref = {}
    for name in ("base", "ops"):
        rows = map(json.loads, source(f"logs/{name}_k72.jsonl").splitlines())
        ref[name] = {r["tag"]: r["output_ids"] for r in rows if r["tag"].startswith("probe")}
        assert len(ref[name]) == 14 and all(len(v) == 64 for v in ref[name].values())
    save("reference.json", json.dumps(ref))

    # Patch launch.sh so KT_ROPE_AIV_SO honors ROPE_FIX_SO and logs it clearly
    launch = source("launch.sh")
    target_line = "export KT_ROPE_AIV_SO=/opt/cut2/libfused_qnorm_rope_aiv.so"
    assert target_line in launch
    launch = launch.replace(
        target_line,
        'export KT_ROPE_AIV_SO="${ROPE_FIX_SO:-/opt/cut2/libfused_qnorm_rope_aiv_tp2.so}"\necho "ROPE_FIX_SO=${KT_ROPE_AIV_SO}"',
        1,
    )
    save("launch.sh", launch)

    save("gate_rope_h64.py", (ROOT / "gate_rope_h64.py").read_text(encoding="utf-8"))
    save("verify.py", (ROOT / "verify.py").read_text(encoding="utf-8"))
    img = source("image-id.txt").strip()
    save("suite.py", SUITE_SRC.replace("__EXPECTED_IMAGE__", repr(img)))

    for p in dest.glob("*.py"):
        compile(p.read_bytes(), str(p), "exec")
    manifest = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
        for p in sorted(dest.iterdir())
    )
    save("inputs.sha256", manifest)
    print(dest)


if __name__ == "__main__":
    assemble(ROOT / "runs" / sys.argv[1])

"""Prepare isolated TP2 P0-A run directory (A1 Arm4 vs Arm5-Full + A2 GPQA-198 + A3 ABBA)."""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P0_TP1 = ROOT.parent / "2026-12-24-taishan-tp1-w4a8-fullstack/runs/tp1-w4a8-20261224-163017-p0"
SPEED_SCRIPTS = ROOT.parent / "2026-12-21-taishan-w4a8-speed/scripts"

SUITE_SRC = '''"""Isolated dual-NPU P0-A controller: A1 (Arm4 vs Arm5-Full) + A2 (GPQA-198) + A3 (ABBA nomtp vs mtp)."""
import json
import os
import re
import shutil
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
eval_src = Path("/data/deploy/think-high-eval-20261220-v1")
EXPECTED_IMAGE = __EXPECTED_IMAGE__
PORT = 18096
DIST_PORT = 29516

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
for rel in ("sglang", "mxfp4-kernel", "w4a8_cache", "cut4", "kt_hcpre_aiv.py",
            "kt_rope_aiv.py", "kt_w8a8_gemv.py", "dsv4_routing_freq.pt"):
    mounts.append((str(speed / rel), "/experiment/" + rel))


def docker(*args):
    return sp.check_output(["sudo", "-n", "docker", *args], text=True, timeout=120).strip()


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
    for idx in ("2", "5"):
        if idx not in stats or stats[idx]["temp"] >= 88:
            raise RuntimeError((f"NPU{idx} health/temperature", stats))
        if idle and f"No running processes found in NPU {idx}" not in smi:
            raise RuntimeError(f"NPU {idx} busy")
    return stats


def run_server_arm(label, enable_cut4, enable_mtp, mem_frac, coalesce_bs, client_cmd):
    global arm, cid
    arm = label
    state("preflight")
    guard(True)
    for port in (PORT, DIST_PORT):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))
    env = dict(
        TAG=arm, PORT=PORT, DIST_PORT=DIST_PORT,
        K_EXP=160, CTX=32768, MEM_FRAC=mem_frac, SWA_RATIO="0.1",
        PREFILL_STREAM=1, KT_PREFILL_W4A8_SPLIT=1,
        ENABLE_OPS123=1, ENABLE_CUT4=int(enable_cut4),
        ENABLE_MTP=int(enable_mtp), ADAPTIVE_CFG="/experiment/adaptive_b4_s2.json",
        KT_W4A8_SAVE_CACHE=0, MAX_RUNNING=8, GRAPH_BS="1 2 4 8",
        COALESCE_TARGET_BS=coalesce_bs, COALESCE_MS="30.0",
        PYTHONDONTWRITEBYTECODE=1,
    )
    cname = f"{run_id}-{arm}"
    args = ["run", "-d", "--init", "--name", cname, "--privileged", "--network", "host", "--shm-size", "64g"]
    for dev in ("davinci2", "davinci5", "davinci_manager", "devmm_svm", "hisi_hdc"):
        args.append("--device=/dev/" + dev)
    args.extend(["-v", f"{root}:/experiment"])
    for src, dst in mounts:
        args.extend(["--mount", f"type=bind,src={src},dst={dst},readonly"])
    for k, v in env.items():
        args.extend(["-e", f"{k}={v}"])
    args.extend(["--entrypoint", "/bin/bash", image, "/experiment/launch.sh"])
    (logs / f"{arm}.argv.json").write_text(json.dumps(args, indent=2))

    logfile = logs / f"{arm}.log"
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
                    with urlopen(f"http://127.0.0.1:{PORT}/health", timeout=4) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(5)
            logtext = logfile.read_text(errors="replace")
            if "layer=42 rank=0/2 K=160 G=0 mode=ssz" not in logtext:
                raise RuntimeError("missing W4A8 layer 42 TP2 audit")
            state("measuring")
            cmd = [x.replace("__CNAME__", cname) for x in client_cmd]
            client = sp.Popen(cmd)
            end = time.monotonic() + 7200
            while client.poll() is None:
                guard()
                if time.monotonic() > end:
                    raise TimeoutError("measurement")
                time.sleep(5)
            if client.returncode:
                raise RuntimeError(f"client exited {client.returncode} for {arm}")
        finally:
            if client and client.poll() is None:
                client.kill()
                client.wait()
            if cid:
                state("cleanup")
                try:
                    docker("stop", "--timeout", "60", cid)
                finally:
                    docker("rm", "-f", cid)
                    cid = None
                if follow:
                    follow.wait(timeout=30)
    time.sleep(6)
    guard(True)
    done.append(arm)
    state("measured_and_cleaned")


def prepare_gpqa_eval():
    outdir = root / "eval_arm5_gpqa_nonthink"
    outdir.mkdir(exist_ok=True)
    shutil.copyfile(eval_src / "hmmt_feb_2026.jsonl", outdir / "hmmt_feb_2026.jsonl")
    src = (eval_src / "eval_think_high.py").read_text(encoding="utf-8")
    src = src.replace("http://127.0.0.1:18082", f"http://127.0.0.1:{PORT}").replace("concurrency=16", "concurrency=4")
    (outdir / "eval_think_high.py").write_text(src, encoding="utf-8")
    return outdir


def main():
    if Path("status.json").exists():
        raise RuntimeError("use a new run directory")
    logs.mkdir()
    state("checking")
    sp.run(["sha256sum", "-c", "inputs.sha256"], check=True)
    assert len(list((speed / "w4a8_cache").glob("layer_*_k160_g0_ssz_q7_*.pt"))) == 86
    for src, _ in mounts:
        if not Path(src).exists():
            raise FileNotFoundError(src)
    img_id = docker("image", "inspect", "--format", "{{.Id}}", image)
    Path("image-id.txt").write_text(img_id)
    assert img_id == EXPECTED_IMAGE, (img_id, EXPECTED_IMAGE)

    # A1: Arm 4 vs Arm 5-Full strict single-variable consistency (only ENABLE_CUT4 flips)
    run_server_arm("arm4_a1", enable_cut4=0, enable_mtp=1, mem_frac="0.90", coalesce_bs=8,
                   client_cmd=[sys.executable, "-u", "client_a1.py", "arm4_a1"])
    run_server_arm("arm5_a1", enable_cut4=1, enable_mtp=1, mem_frac="0.90", coalesce_bs=8,
                   client_cmd=[sys.executable, "-u", "client_a1.py", "arm5_a1"])

    # A2: Arm 5-Full GPQA-Diamond Non-Think 198-q (exact match to Arm 4 GPQA config: c=4, coalesce=1)
    gpqa_dir = prepare_gpqa_eval()
    run_server_arm("arm5_gpqa", enable_cut4=1, enable_mtp=1, mem_frac="0.90", coalesce_bs=1,
                   client_cmd=[sys.executable, "-u", str(gpqa_dir / "eval_think_high.py"), str(gpqa_dir), "__CNAME__", "gpqa_nonthink"])

    # A3: Strict ABBA (Arm 5B-Full No-MTP vs Arm 5-Full Adaptive MTP2)
    run_server_arm("ab_nomtp_a", enable_cut4=1, enable_mtp=0, mem_frac="0.88", coalesce_bs=8,
                   client_cmd=[sys.executable, "-u", "client_a3.py", "ab_nomtp_a"])
    run_server_arm("ab_mtp_a", enable_cut4=1, enable_mtp=1, mem_frac="0.90", coalesce_bs=8,
                   client_cmd=[sys.executable, "-u", "client_a3.py", "ab_mtp_a"])
    run_server_arm("ab_mtp_b", enable_cut4=1, enable_mtp=1, mem_frac="0.90", coalesce_bs=8,
                   client_cmd=[sys.executable, "-u", "client_a3.py", "ab_mtp_b"])
    run_server_arm("ab_nomtp_b", enable_cut4=1, enable_mtp=0, mem_frac="0.88", coalesce_bs=8,
                   client_cmd=[sys.executable, "-u", "client_a3.py", "ab_nomtp_b"])

    guard(True)
    # Build relative-path results manifest
    rels = ["p0a_inputs.json", "thermal.jsonl", "image-id.txt"]
    rels += [str(p.relative_to(root)) for p in sorted(logs.iterdir())]
    for p in sorted(gpqa_dir.iterdir()):
        if p.is_file():
            rels.append(str(p.relative_to(root)))
    with open("results.sha256", "w") as out:
        sp.run(["sha256sum", *rels], stdout=out, check=True)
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
    assert re.fullmatch(r"tp2-w4a8-\d{8}-\d{6}-p0a[a-z0-9-]*", dest.name)
    dest.mkdir(parents=True, exist_ok=False)

    expected = {}
    for manifest in ("inputs.sha256", "retrieved.sha256"):
        for line in (P0_TP1 / manifest).read_text().splitlines():
            digest, name = line.split()
            expected[name] = digest

    def p0_src(name):
        b = (P0_TP1 / name).read_bytes()
        assert hashlib.sha256(b).hexdigest() == expected[name], name
        return b.decode("utf-8")

    def save(name, s):
        (dest / name).write_bytes(s.replace("\r\n", "\n").encode("utf-8"))

    # 1. Freeze p0a_inputs.json from verified fixed.json
    fixed = json.loads(p0_src("fixed.json"))
    assert expected["fixed.json"] == "213fcc28b236093dc83a6bede10288b22f8b34d1b3c3417e3c56e0e519fa9ad1"
    base_1024 = list(fixed["1024"])
    assert len(base_1024) == 1024 and len(fixed["4096"]) == 4096
    # Build 8 distinct valid 1024-token sequences for B4/B8 concurrent batches
    # by deterministically picking distinct interior tokens from base_1024 itself for position 2.
    distinct_toks = []
    for tok in base_1024[3:40]:
        if tok not in distinct_toks and tok != base_1024[2]:
            distinct_toks.append(tok)
        if len(distinct_toks) == 8:
            break
    assert len(distinct_toks) == 8
    b1024 = []
    for i in range(8):
        seq = list(base_1024)
        seq[2] = distinct_toks[i]
        assert len(seq) == 1024
        b1024.append(seq)
    assert len({tuple(s) for s in b1024}) == 8

    save("p0a_inputs.json", json.dumps(dict(b1=fixed, b1024=b1024)))
    save("legacy.py", p0_src("legacy.py"))
    save("adaptive_b4_s2.json", (SPEED_SCRIPTS / "adaptive_b4_s2.json").read_text(encoding="utf-8"))

    # 2. Adapt launch_w4a8_speed.sh for isolated PORT/DIST_PORT
    launch = (SPEED_SCRIPTS / "launch_w4a8_speed.sh").read_text(encoding="utf-8")
    assert "--dist-init-addr 127.0.0.1:29506" in launch
    launch = launch.replace("--dist-init-addr 127.0.0.1:29506", '--dist-init-addr "127.0.0.1:${DIST_PORT:-29516}"')
    launch = launch.replace('ADAPTIVE_CFG="${ADAPTIVE_CFG:-/experiment/scripts/adaptive_b4_s2.json}"', 'ADAPTIVE_CFG="${ADAPTIVE_CFG:-/experiment/adaptive_b4_s2.json}"')
    save("launch.sh", launch)

    save("client_a1.py", (ROOT / "client_a1.py").read_text(encoding="utf-8"))
    save("client_a3.py", (ROOT / "client_a3.py").read_text(encoding="utf-8"))
    img = p0_src("image-id.txt").strip()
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

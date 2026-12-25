"""Prepare and launch isolated P1-D experiment on taishan:
  - Arm 1: arm5b_oob_breakdown (Arm 5B-Full No-MTP, B1/B4 out-of-graph 3-4ms breakdown)
  - Arm 2: arm5a_longctx_64k   (Arm 5A-Full MTP2, 4K -> 16K -> 32K -> 48K -> 64K needle staircase)
"""
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TS = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y%m%d-%H%M%S")
RUN_ID = f"p1d-longctx-oob-{TS}"
REMOTE = f"/data/deploy/{RUN_ID}"


SUITE_PY = r'''"""Isolated dual-NPU P1-D controller:
  1) arm5b_oob_breakdown : Out-of-graph 3-4ms breakdown (Arm 5B-Full, No-MTP)
  2) arm5a_longctx_64k   : Arm 5A-Full (MTP2) 4K/16K/32K/48K/64K Needle-in-a-Haystack staircase
"""
import hashlib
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
logs.mkdir(parents=True, exist_ok=True)
image = "dsv4-tp2-trial:20261111-kv-cap"
speed = Path("/data/deploy/dsv4-w4a8-speed-20261221")
EXPECTED_IMAGE = "sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e"
PORT = 18098
DIST_PORT = 29518

done = []
cid = None
arm = None

base_mounts = [(x, x) for x in ("/usr/local/Ascend/driver", "/usr/local/Ascend/firmware", "/usr/local/dcmi", "/usr/local/sbin/npu-smi")]
base_mounts += [
    ("/data/llm", "/models"),
    ("/data/deploy/dsv4-20261104", "/workspace"),
    ("/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python", "/opt/pypkg/kt_kernel"),
    ("/data/deploy/hcpre-aiv-gate-20261217", "/opt/cut1"),
    ("/data/deploy/rope-aiv-gate-20261217", "/opt/cut2"),
    ("/data/deploy/w8a8-gemv-gate-20261217", "/opt/cut3"),
]
for rel in ("sglang", "mxfp4-kernel", "w4a8_cache", "cut4", "kt_hcpre_aiv.py",
            "kt_rope_aiv.py", "kt_w8a8_gemv.py", "dsv4_routing_freq.pt"):
    base_mounts.append((str(speed / rel), "/experiment/" + rel))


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
        r"\|\s*(2|5)\s+910B4-1\s+\|\s+OK\s+\|\s+([\d.]+)\s+(\d+)[^\n]*\n[^\n]*?\s(\d+)\s*/\s*65536", smi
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


def stop_container():
    global cid
    if cid:
        try:
            docker("rm", "-f", cid)
        except Exception:
            pass
        cid = None
    for _ in range(30):
        try:
            guard(True)
            return
        except Exception:
            time.sleep(2)
    guard(True)


def run_arm(label, extra_env, extra_mounts, client_cmd_fn):
    global arm, cid
    arm = label
    state("preflight")
    guard(True)
    for port in (PORT, DIST_PORT):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))

    env = dict(
        TAG=label,
        PORT=str(PORT),
        DIST_PORT=str(DIST_PORT),
        K_EXP="160",
        PREFILL_STREAM="1",
        KT_PLACEMENT="frequency",
        ENABLE_OPS123="1",
        ENABLE_CUT4="1",
        COALESCE_TARGET_BS="1",
        COALESCE_MS="0.0",
        MAX_RUNNING="8",
        GRAPH_BS="1 2 4 8",
    )
    env.update(extra_env)

    cname = f"{run_id}-{label}"
    cmd = [
        "run", "-d", "--init", "--name", cname, "--restart", "no",
        "--network", "host", "--ipc", "host", "--privileged",
        "--security-opt", "seccomp=unconfined",
        "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
        "-v", f"{root}:/experiment",
    ]
    for src, dst in base_mounts + extra_mounts:
        cmd += ["-v", f"{src}:{dst}"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += ["--entrypoint", "/bin/bash", image, "/experiment/launch.sh"]

    (logs / f"{label}.argv.json").write_text(json.dumps(dict(cmd=cmd, env=env), indent=2))
    cid = docker(*cmd)
    state("starting")

    try:
        t0 = time.monotonic()
        while True:
            if time.monotonic() - t0 > 900:
                raise RuntimeError(f"{label} health timeout")
            guard(False)
            st = docker("inspect", "-f", "{{.State.Status}}", cid)
            if st != "running":
                raise RuntimeError(f"{label} container exited early: {st}")
            try:
                with urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(3)

        state("measuring")
        client_cmd = client_cmd_fn(cname)
        proc = sp.Popen(client_cmd)
        while proc.poll() is None:
            guard(False)
            time.sleep(5)
        if proc.returncode != 0:
            raise RuntimeError(f"{label} client rc={proc.returncode}")
        done.append(label)
    finally:
        if cid:
            try:
                out = sp.run(["sudo", "-n", "docker", "logs", cid], capture_output=True, text=True, errors="replace", timeout=60)
                (logs / f"{label}.log").write_text((out.stdout or "") + (out.stderr or ""), encoding="utf-8")
            except Exception as exc:
                print(f"WARN log capture {label}: {exc}", flush=True)
        state("cleanup")
        stop_container()
        state("measured_and_cleaned")


def write_sha256():
    files = []
    for p in sorted(logs.iterdir()):
        if p.is_file():
            files.append(p)
    for name in ("thermal.jsonl", "image-id.txt", "point.json", "scheduler.patch.diff", "p1d_step_probe.py"):
        p = root / name
        if p.is_file():
            files.append(p)
    lines = []
    for p in files:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {p.relative_to(root)}")
    (root / "results.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    img_id = docker("image", "inspect", "-f", "{{.Id}}", image)
    (root / "image-id.txt").write_text(img_id + "\n")
    assert img_id == EXPECTED_IMAGE, f"Image mismatch: {img_id}"

    def on_sig(signum, _):
        stop_container()
        sys.exit(128 + signum)
    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    # Arm 1: Out-of-Graph 3-4ms Breakdown on Arm 5B-Full (No-MTP)
    run_arm(
        label="arm5b_oob_breakdown",
        extra_env=dict(
            ENABLE_MTP="0",
            CTX="32768",
            MEM_FRAC="0.88",
            SWA_RATIO="0.1",
            MAX_TOTAL_TOKENS="0",
            KT_P1D_STEP_PROBE="1",
        ),
        extra_mounts=[
            (str(root / "patched_scheduler.py"), "/experiment/sglang/python/sglang/srt/managers/scheduler.py:ro"),
        ],
        client_cmd_fn=lambda cname: [sys.executable, str(root / "client_arm1_oob.py"), str(PORT), str(root)],
    )

    # Arm 2: Arm 5A-Full (MTP2) Long-Context Staircase (4K -> 16K -> 32K -> 48K -> 64K)
    run_arm(
        label="arm5a_longctx_64k",
        extra_env=dict(
            ENABLE_MTP="1",
            CTX="65536",
            MEM_FRAC="0.88",
            SWA_RATIO="0.20",
            MAX_TOTAL_TOKENS="147456",
            KT_P1D_STEP_PROBE="0",
        ),
        extra_mounts=[],
        client_cmd_fn=lambda cname: [sys.executable, str(root / "client_arm2_longctx.py"), str(PORT), str(root), cname],
    )

    write_sha256()
    state("complete", cleanup_verified=True)


if __name__ == "__main__":
    main()
'''


def run_ssh(script: str):
    r = subprocess.run(
        ["ssh", "taishan", "bash", "-s"],
        input=script.replace("\r\n", "\n").encode("utf-8"),
        capture_output=True,
    )
    out = r.stdout.decode("utf-8", errors="replace")
    err = r.stderr.decode("utf-8", errors="replace")
    if r.returncode != 0:
        print("STDOUT:\n", out)
        print("STDERR:\n", err)
        raise RuntimeError(f"ssh failed rc={r.returncode}")
    return out


def main():
    print(f"[PREPARE] RUN_ID={RUN_ID}")
    run_dir = HERE / "runs" / RUN_ID
    run_dir.mkdir(parents=True, exist_ok=True)
    (HERE / "suite.py").write_text(SUITE_PY, encoding="utf-8")

    # 1. Create remote directory & copy base launch.sh + adaptive config, create isolated patched_scheduler.py
    setup_sh = f"""
set -euo pipefail
mkdir -p "{REMOTE}/logs"
cp /data/deploy/tp2-w4a8-20261224-235344-p0a/adaptive_b4_s2.json "{REMOTE}/adaptive_b4_s2.json"
cp /data/deploy/tp2-w4a8-20261224-235344-p0a/launch.sh "{REMOTE}/launch.sh"

# Add optional --max-total-tokens support to launch.sh without altering anything else
python3 - "{REMOTE}/launch.sh" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
txt = p.read_text()
anchor = 'if [ "${{ENABLE_MTP}}" = "1" ]; then'
add = '''if [ "${{MAX_TOTAL_TOKENS:-0}}" != "0" ]; then
  EXTRA_ARGS+=(--max-total-tokens "${{MAX_TOTAL_TOKENS}}")
fi
'''
assert anchor in txt
txt = txt.replace(anchor, add + anchor, 1)
p.write_text(txt)
PY

# Create isolated patched_scheduler.py (NEVER touches dsv4-w4a8-speed/sglang)
python3 - "{REMOTE}/patched_scheduler.py" "{REMOTE}/scheduler.patch.diff" <<'PY'
import difflib, pathlib, sys
src_path = pathlib.Path("/data/deploy/dsv4-w4a8-speed-20261221/sglang/python/sglang/srt/managers/scheduler.py")
dst_path = pathlib.Path(sys.argv[1])
diff_path = pathlib.Path(sys.argv[2])
orig = src_path.read_text(encoding="utf-8")
anchor = "        self.enable_overlap = not server_args.disable_overlap_schedule and not use_mlx()"
assert anchor in orig, "anchor not found in scheduler.py"
hook = anchor + '''
        if os.environ.get("KT_P1D_STEP_PROBE", "0") == "1":
            import p1d_step_probe as _p1d_probe
            _p1d_probe.install()'''
patched = orig.replace(anchor, hook, 1)
dst_path.write_text(patched, encoding="utf-8")
diff = "".join(difflib.unified_diff(
    orig.splitlines(keepends=True),
    patched.splitlines(keepends=True),
    fromfile="sglang/srt/managers/scheduler.py",
    tofile="patched_scheduler.py",
))
diff_path.write_text(diff, encoding="utf-8")
print(diff)
PY
"""
    print(run_ssh(setup_sh))

    # 2. Upload scripts
    for fn in ("p1d_step_probe.py", "client_arm1_oob.py", "client_arm2_longctx.py", "suite.py"):
        # Ensure LF line endings before scp
        p = HERE / fn
        lf_bytes = p.read_bytes().replace(b"\r\n", b"\n")
        tmp = run_dir / fn
        tmp.write_bytes(lf_bytes)
        subprocess.check_call(["scp", str(tmp), f"taishan:{REMOTE}/{fn}"])

    # 3. Record point.json & syntax-check all python scripts on taishan, then launch systemd-run
    point = dict(
        run_id=RUN_ID,
        created_at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        arms=["arm5b_oob_breakdown", "arm5a_longctx_64k"],
        purpose="P1-D: (1) Single-request out-of-graph 3-4ms breakdown on Arm 5B-Full; (2) Arm 5A-Full 4K->64K long-context needle staircase.",
    )
    (run_dir / "point.json").write_text(json.dumps(point, indent=2) + "\n", encoding="utf-8")
    subprocess.check_call(["scp", str(run_dir / "point.json"), f"taishan:{REMOTE}/point.json"])

    launch_sh = f"""
set -euo pipefail
cd "{REMOTE}"
python3 -m py_compile p1d_step_probe.py client_arm1_oob.py client_arm2_longctx.py suite.py patched_scheduler.py
bash -n launch.sh
echo "SYNTAX_OK"
sudo -n systemd-run --unit "{RUN_ID}" --working-directory "{REMOTE}" \
  --property="StandardOutput=append:{REMOTE}/stdout.log" \
  --property="StandardError=append:{REMOTE}/stderr.log" \
  --uid=ppb --gid=ppb \
  /usr/bin/python3 -u "{REMOTE}/suite.py"
sleep 2
systemctl status "{RUN_ID}.service" --no-pager -l | head -n 15
"""
    print(run_ssh(launch_sh))
    print(f"[LAUNCHED] {RUN_ID} -> {REMOTE}")


if __name__ == "__main__":
    main()

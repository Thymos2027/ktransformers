"""Local Thermally-Guarded Orchestrator for the 64K Rerun of the 37 Truncated Think High Items."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-27-taishan-residency-ablation"))
from telemetry_policy import direct_sample
from thermal_policy import SustainedTemperature

REF_4WAY = "/data/deploy/dual-4way-matrix-20261217-122311"
KT_SB_PY = "/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python"
IMAGE = "sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e"
ORIGINAL = "dsv4-kt-20261104"


def command(args, timeout: int = 120) -> str:
    r = subprocess.run(
        args, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if r.returncode:
        raise RuntimeError(f"{args[0]} failed ({r.returncode}): {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout.strip()


def ssh(*args, timeout: int = 120) -> str:
    return command(["ssh", "-n", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "taishan", shlex.join(args)], timeout)


def docker(*args, timeout: int = 120) -> str:
    return ssh("sudo", "-n", "docker", *args, timeout=timeout)


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def container_state(name: str) -> dict:
    return json.loads(docker("inspect", "--format", "{{json .State}}", name))


def telemetry(run: Path, policy: SustainedTemperature) -> dict:
    sample = direct_sample()
    alarm = policy.check(sample["cards"], sample["sampled_at"])
    if len(sample["fans"]) != 4 or min(sample["fans"].values()) < 4500:
        alarm = f"Fan telemetry missing or below 4500 RPM: {sample['fans']}"
    if sample["acquisition_seconds"] > 10:
        alarm = "Fan/NPU telemetry took more than 10 seconds to acquire"
    with (run / "thermal.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(sample) + "\n")
    if alarm:
        raise RuntimeError(alarm)
    return sample


def wait_idle(run: Path, policy: SustainedTemperature) -> dict:
    for _ in range(20):
        s = telemetry(run, policy)
        if all(f"No running processes found in NPU {n}" in s["npu_raw"] for n in (2, 5)):
            return s
        time.sleep(2)
    s = telemetry(run, policy)
    if not all(f"No running processes found in NPU {n}" in s["npu_raw"] for n in (2, 5)):
        raise RuntimeError("TaiShan NPU 2 and NPU 5 must both be idle before launching!")
    return s


def start_container(name: str, remote: str) -> str:
    args = [
        "run", "-d", "--init", "--name", name, "--restart", "no", "--network", "host",
        "--ipc", "host", "--privileged", "--security-opt", "seccomp=unconfined",
        "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
        "--volumes-from", ORIGINAL + ":ro",
        "-v", remote + ":/experiment:rw",
        "-v", KT_SB_PY + ":/opt/pypkg/kt_kernel:ro",
        "-w", "/experiment",
    ]
    for d in ("davinci2", "davinci5", "davinci_manager", "devmm_svm", "hisi_hdc"):
        args.extend(["--device", "/dev/" + d])
    return docker(*args, "--entrypoint", "/bin/bash", IMAGE, "/experiment/launch_eval_64k.sh")


def stop_container(name: str, run: Path) -> None:
    listing = docker("ps", "-a", "--filter", f"name=^{name}$", "--format", "{{.Names}}")
    if listing != name:
        return
    state = container_state(name)
    if state["Running"]:
        docker("stop", "--time", "45", name, timeout=90)
    for _ in range(15):
        state = container_state(name)
        if not state["Running"]:
            break
        time.sleep(2)
    logs = subprocess.run(
        ["ssh", "-n", "-T", "-o", "BatchMode=yes", "taishan", shlex.join(["sudo", "-n", "docker", "logs", name])],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    (run / "server.container.log").write_text((logs.stdout or "") + (logs.stderr or ""), encoding="utf-8")
    write_json(run / "server.container-state.json", state)
    docker("rm", "-f", name, timeout=30)


def sync_back(remote: str, run: Path, stages: list[str]) -> None:
    fnames = ["eval-bench.log", "eval-summary.json"]
    for st in stages:
        fnames.extend([f"{st}-records.jsonl", f"{st}-summary.json"])
    for rel in fnames:
        subprocess.run(
            ["scp", "-q", f"taishan:{remote}/{rel}", str(run / rel)],
            capture_output=True, text=True, timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def main():
    stages_arg = sys.argv[1] if len(sys.argv) > 1 else "hmmt_think_64k,gpqa_think_64k"
    run_id = sys.argv[2] if len(sys.argv) > 2 else "think-high-64k-rerun-20261220-v1"
    timeout_s = int(sys.argv[3]) if len(sys.argv) > 3 else 43200
    stages = [s.strip() for s in stages_arg.split(",") if s.strip()]

    remote = f"/data/deploy/{run_id}"
    run = HERE / "runs" / run_id
    run.mkdir(parents=True, exist_ok=True)
    policy = SustainedTemperature()

    for pyf in ("eval_think_high.py", "eval_think_high_64k.py"):
        compile((HERE / pyf).read_text(encoding="utf-8"), pyf, "exec")

    print(f"=== Think High 64K Rerun: run_id={run_id} stages={stages} timeout={timeout_s}s ===", flush=True)
    if container_state(ORIGINAL)["Running"]:
        raise RuntimeError(f"Original container {ORIGINAL} must remain stopped")
    wait_idle(run, policy)

    ssh("mkdir", "-p", remote, f"{remote}/logs", f"{remote}/mxfp4-kernel")
    for src, dst_name in (
        (HERE / "launch_eval_64k.sh", "launch_eval_64k.sh"),
        (HERE / "eval_think_high.py", "eval_think_high.py"),
        (HERE / "eval_think_high_64k.py", "eval_think_high_64k.py"),
        (HERE / "truncated_37_manifest.json", "truncated_37_manifest.json"),
        (HERE / "datasets" / "hmmt_feb_2026.jsonl", "hmmt_feb_2026.jsonl"),
    ):
        command(["scp", "-q", str(src), f"taishan:{remote}/{dst_name}"], timeout=60)

    ssh("bash", "-lc", f"""
set -e
sed -i 's/\\r$//' {remote}/launch_eval_64k.sh && chmod +x {remote}/launch_eval_64k.sh
cp -af {REF_4WAY}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libmxfp4fast.so
cp -af {REF_4WAY}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/libkthostcopy.so
chmod +x {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so
if [ ! -d {remote}/sglang ]; then
  cp -a {REF_4WAY}/sglang {remote}/sglang
fi
""", timeout=180)

    cname = f"{run_id}-tp2"
    stop_container(cname, run)
    wait_idle(run, policy)
    write_json(run / "status.json", {"phase": "running", "run_id": run_id, "stages": stages})
    start_container(cname, remote)

    remote_log = f"{remote}/eval-bench.log"
    pid = ssh(
        "bash", "-c",
        f"nohup python3 {remote}/eval_think_high_64k.py {remote} {cname} {shlex.quote(stages_arg)} "
        f"> {remote_log} 2>&1 < /dev/null & echo $!",
    ).strip()
    print(f"[REMOTE 64K EVAL] pid={pid} container={cname}", flush=True)

    deadline = time.monotonic() + timeout_s
    failed_err = None
    last_lines = 0
    try:
        while time.monotonic() < deadline:
            telemetry(run, policy)
            alive = ssh("bash", "-c", f"kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD").strip() == "ALIVE"
            out_txt = ssh("bash", "-c", f"cat {remote_log} 2>/dev/null || true")
            lines = out_txt.splitlines()
            if len(lines) > last_lines:
                for ln in lines[last_lines:]:
                    print(ln, flush=True)
                last_lines = len(lines)
            if not alive:
                break
            st = container_state(cname)
            if not st["Running"]:
                failed_err = f"Container {cname} exited early with code {st.get('ExitCode')}"
                break
            time.sleep(5)
        else:
            failed_err = f"64K Rerun exceeded {timeout_s}s timeout"
    finally:
        ssh("bash", "-c", f"kill {pid} 2>/dev/null || true", timeout=15)
        stop_container(cname, run)
        wait_idle(run, policy)
        sync_back(remote, run, stages)

    if failed_err or not (run / "eval-summary.json").is_file():
        write_json(run / "status.json", {"phase": "failed", "run_id": run_id, "error": failed_err})
        raise RuntimeError(f"64K Rerun failed: {failed_err}")

    thermal_samples = [json.loads(l) for l in (run / "thermal.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_sum = json.loads((run / "eval-summary.json").read_text(encoding="utf-8"))
    eval_sum["thermal"] = {
        "samples": len(thermal_samples),
        "npu2_max_c": max(x["cards"]["2"]["temperature_c"] for x in thermal_samples),
        "npu5_max_c": max(x["cards"]["5"]["temperature_c"] for x in thermal_samples),
        "min_fan_rpm": min(min(x["fans"].values()) for x in thermal_samples),
    }
    eval_sum["cleanup_verified"] = True
    eval_sum["completed_at"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()
    write_json(run / "final-summary.json", eval_sum)
    write_json(run / "status.json", {"phase": "completed", "run_id": run_id, "passed": True})
    print("=== 64K RERUN COMPLETED & CLEANED UP ===", flush=True)


if __name__ == "__main__":
    main()

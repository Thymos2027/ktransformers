"""Prepare isolated P0-C run directory (4-domain generalization + model validation + W8->W4 ablation)."""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P0_TP1 = ROOT.parent / "2026-12-24-taishan-tp1-w4a8-fullstack/runs/tp1-w4a8-20261224-163017-p0"

LAUNCH_SH = '''#!/usr/bin/env bash
set -Eeo pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/experiment/sglang
export DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p "${DSV4_LOG_DIR}" /experiment/prof_out

ulimit -n 65536
export ASCEND_RT_VISIBLE_DEVICES=0
unset KT_NPU_EXPERIMENTAL_TP2 KT_NPU_EXPERIMENTAL_EP2 KT_SKIP_R1_ZERO_ADD
if [ "$TP" = 2 ]; then
  export ASCEND_RT_VISIBLE_DEVICES=0,1 KT_NPU_EXPERIMENTAL_TP2=1 KT_SKIP_R1_ZERO_ADD=1
  export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=300
fi
export SGLANG_SET_CPU_AFFINITY=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export PYTHONPATH="/opt/pypkg:/experiment/sglang/python:/opt/w4a8_src:/opt/cut4:${PYTHONPATH:-}"

export KT_NPU_GRAPH_PROF=1
export KT_RESIDENT_4BIT_MODE="${BIT_MODE}"
export KT_DSV4_FAST_GRAPH_META=1
export KT_PREFILL_STREAM=0
export KT_PREFILL_OPT=0
export KT_DYNAMIC_RESIDENT=0
export KT_DYNAMIC_RESIDENT_GUARD=0
export KT_DECODE_RESIDENCY=0

# Align 100% with 2026-12-24 forced-split T(m) baseline (standard CANN ops, no MTP, Shared Overlap=1)
export KT_HCPRE_AIV=0
export KT_ROPE_STEP_CACHE=0
export KT_FUSED_QNORM_ROPE_AIV=0
export KT_W8A8_NZ_GEMV=0
export KT_BF16_QKV_CUBE=0
export KT_FUSED_MASK_ROUTE_AIV=0

export KT_ALL_RESIDENT_ORACLE=0
export KT_SPLIT_BALANCE_MODE=0
export KT_SPLIT_INIT_CPU=-1
export KT_SIDE_STREAM=1
export KT_DECODE_FAST_CB=1
export KT_OVERLAP_SHARED_EXPERTS=1
export KT_MOE_SMALL_BATCH_NEON=1
export KT_SHARED_EXPERTS_STREAM=0
export KT_GGUF_TEMPLATE="$DSV4_GGUF_TEMPLATE"
export KT_COALESCE_CFG_PATH="/experiment/coalesce_cfg.json"

export KT_W4A8_GROUP_SIZE=0
export KT_W4A8_QUANT_MODE=ssz
export KT_W4A8_QMAX=7
export KT_W4A8_QUANT_CHUNK=32
if [ "$TP" = 1 ]; then export KT_W4A8_QUANT_CHUNK=16; fi
export KT_W4A8_CACHE_DIR=""
export KT_W4A8_SAVE_CACHE=0
if [ "$BIT_MODE" = "w4a8" ] && [ "$PLACEMENT" = "frequency" ]; then
  case "$TP-$K" in
    1-72) export KT_W4A8_CACHE_DIR=/opt/w4a8_src/w4a8_cache_tp1 ;;
    2-160) export KT_W4A8_CACHE_DIR=/opt/w4a8_src/w4a8_cache ;;
  esac
fi

EXTRA_ARGS=()
if [ "$PLACEMENT" = "frequency" ]; then
  EXTRA_ARGS+=(--kt-expert-placement-strategy frequency --kt-activation-freq-path /opt/w4a8_src/dsv4_routing_freq.pt)
else
  EXTRA_ARGS+=(--kt-expert-placement-strategy prefix)
fi

echo "[P0C LAUNCH] TAG=$TAG TP=$TP K=$K BIT=$BIT_MODE PLACE=$PLACEMENT MF=$MEM_FRAC CACHE=$KT_W4A8_CACHE_DIR"
exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size "$TP" --expert-parallel-size 1 \
  --pp-size 1 --data-parallel-size 1 \
  --moe-a2a-backend none --page-size 128 --quantization compressed-tensors \
  --disable-shared-experts-fusion --dtype bfloat16 --trust-remote-code \
  --disable-radix-cache --mem-fraction-static "${MEM_FRAC}" \
  --context-length 8192 --max-prefill-tokens 16384 --chunked-prefill-size 16384 \
  --swa-full-tokens-ratio 0.5 --max-total-tokens 147456 \
  --random-seed 20261111 --watchdog-timeout 1800 \
  --kt-method LLAMAFILE --kt-num-gpu-experts "$K" \
  "${EXTRA_ARGS[@]}" \
  --kt-weight-path "${DSV4_GGUF_TEMPLATE}" \
  --kt-threadpool-count 4 --kt-cpuinfer 96 \
  --max-running-requests 8 --cuda-graph-bs-decode 1 2 4 8 \
  --enable-metrics --stream-interval 1 --decode-log-interval 10 \
  --dist-init-addr "127.0.0.1:${DIST_PORT}" --host 127.0.0.1 --port "${PORT}"
'''

SUITE_SRC = '''"""Isolated P0-C controller: 4-domain generalization + model validation + W8->W4 causal ablation."""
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
bal_sglang = Path("/data/deploy/dsv4-w4a8-balance-20261224/sglang")
EXPECTED_IMAGE = __EXPECTED_IMAGE__
PORT = 18097
DIST_PORT = 29517

done = []
cid = None
arm = None

mounts = [(x, x) for x in ("/usr/local/Ascend/driver", "/usr/local/Ascend/firmware", "/usr/local/dcmi", "/usr/local/sbin/npu-smi")]
mounts += [
    ("/data/llm", "/models"),
    ("/data/deploy/dsv4-20261104", "/workspace"),
    ("/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python", "/opt/pypkg/kt_kernel"),
    (str(bal_sglang), "/experiment/sglang"),
    (str(speed), "/opt/w4a8_src"),
    (str(speed / "cut4"), "/opt/cut4"),
]

ARMS = [
    ("tp2_w4_k160_freq", 2, 160, "w4a8", "frequency", "0.90", "full"),
    ("tp1_w4_k72_freq",  1,  72, "w4a8", "frequency", "0.90", "full"),
    ("abl_w8_k64_prefix",2,  64, "off",  "prefix",    "0.90", "core"),
    ("abl_w8_k64_freq",  2,  64, "off",  "frequency", "0.90", "core"),
    ("abl_w4_k64_freq",  2,  64, "w4a8", "frequency", "0.90", "core"),
    ("abl_w4_k128_freq", 2, 128, "w4a8", "frequency", "0.90", "core"),
]


def docker(*args):
    return sp.check_output(["sudo", "-n", "docker", *args], text=True, timeout=120).strip()


def state(phase, **extra):
    row = dict(run_id=run_id, pid=os.getpid(), time=time.strftime("%F %T %Z"), arm=arm,
               phase=phase, container=cid, completed=list(done), **extra)
    print(json.dumps(row), flush=True)
    Path("status.tmp").write_text(json.dumps(row, indent=2))
    Path("status.tmp").replace("status.json")


def guard(tp=2, idle=False):
    smi = sp.check_output(["npu-smi", "info"], text=True, timeout=15)
    stats = {}
    for idx, power, temp, used in re.findall(
        r"\\|\\s*(2|5)\\s+910B4-1\\s+\\|\\s+OK\\s+\\|\\s+([\\d.]+)\\s+(\\d+)[^\\n]*\\n[^\\n]*?\\s(\\d+)\\s*/\\s*65536", smi
    ):
        stats[idx] = dict(power=float(power), temp=int(temp), hbm=int(used))
    with open("thermal.jsonl", "a") as f:
        print(json.dumps(dict(time=time.time(), arm=arm, stats=stats)), file=f)
    devs = ("2",) if tp == 1 else ("2", "5")
    for idx in devs:
        if idx not in stats or stats[idx]["temp"] >= 88:
            raise RuntimeError((f"NPU{idx} health/temperature", stats))
        if idle and f"No running processes found in NPU {idx}" not in smi:
            raise RuntimeError(f"NPU {idx} busy")
    return stats


def run_arm(label, tp, k, bit_mode, placement, mem_frac, scope):
    global arm, cid
    arm = label
    state("preflight")
    guard(tp=2, idle=True)
    for p in ("probe.json", "prof_arm.json", "routes.jsonl", "prof_events_rank0.jsonl", "prof_events_rank1.jsonl"):
        fp = Path(p)
        if fp.exists():
            try:
                fp.unlink()
            except PermissionError:
                sp.run(["sudo", "-n", "rm", "-f", str(fp)], check=True)
    Path("coalesce_cfg.json").write_text(json.dumps(dict(target_bs=1, coalesce_ms=0)))
    for port in (PORT, DIST_PORT):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))
    env = dict(
        TAG=arm, TP=tp, K=k, BIT_MODE=bit_mode, PLACEMENT=placement,
        MEM_FRAC=mem_frac, PORT=PORT, DIST_PORT=DIST_PORT, PYTHONDONTWRITEBYTECODE=1,
    )
    cname = f"{run_id}-{arm}"
    devs = ["davinci2"] + (["davinci5"] if tp == 2 else []) + ["davinci_manager", "devmm_svm", "hisi_hdc"]
    args = ["run", "-d", "--init", "--name", cname, "--privileged", "--network", "host", "--shm-size", "64g"]
    for dev in devs:
        args.append("--device=/dev/" + dev)
    args.extend(["-v", f"{root}:/experiment"])
    for src, dst in mounts:
        args.extend(["--mount", f"type=bind,src={src},dst={dst},readonly"])
    for ek, ev in env.items():
        args.extend(["-e", f"{ek}={ev}"])
    args.extend(["--entrypoint", "/bin/bash", image, "/experiment/launch.sh"])
    (logs / f"{arm}.argv.json").write_text(json.dumps(args, indent=2))

    logfile = logs / f"{arm}.log"
    client = follow = None
    with logfile.open("xb") as log:
        try:
            cid = docker(*args)
            state("starting")
            follow = sp.Popen(["sudo", "-n", "docker", "logs", "-f", cid], stdout=log, stderr=sp.STDOUT)
            deadline = time.monotonic() + 2400
            while True:
                guard(tp=tp)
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
            state("measuring")
            client = sp.Popen([sys.executable, "-u", "client_p0c.py", arm, str(tp), str(k), bit_mode, placement, scope])
            end = time.monotonic() + 5400
            while client.poll() is None:
                guard(tp=tp)
                if time.monotonic() > end:
                    raise TimeoutError("measurement")
                time.sleep(5)
            if client.returncode:
                raise RuntimeError(f"client_p0c exited {client.returncode} for {arm}")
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
    guard(tp=2, idle=True)
    done.append(arm)
    state("measured_and_cleaned")


def main():
    if Path("status.json").exists():
        raise RuntimeError("use a new run directory")
    logs.mkdir()
    state("checking")
    sp.run(["sha256sum", "-c", "inputs.sha256"], check=True)
    for src, _ in mounts:
        if not Path(src).exists():
            raise FileNotFoundError(src)
    img_id = docker("image", "inspect", "--format", "{{.Id}}", image)
    Path("image-id.txt").write_text(img_id)
    assert img_id == EXPECTED_IMAGE, (img_id, EXPECTED_IMAGE)
    for cfg in ARMS:
        run_arm(*cfg)
    guard(tp=2, idle=True)
    rels = ["p0c_prompts.json", "p0c_tokenized.json", "thermal.jsonl", "image-id.txt"]
    rels += [str(p.relative_to(root)) for p in sorted(logs.iterdir())]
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
    assert re.fullmatch(r"p0c-gen-\d{8}-\d{6}[a-z0-9-]*", dest.name)
    dest.mkdir(parents=True, exist_ok=False)

    def save(name, s):
        (dest / name).write_bytes(s.replace("\r\n", "\n").encode("utf-8"))

    prompts_txt = (ROOT / "p0c_prompts.json").read_text(encoding="utf-8")
    assert len(json.loads(prompts_txt)["items"]) == 40
    save("p0c_prompts.json", prompts_txt)
    save("launch.sh", LAUNCH_SH)
    save("client_p0c.py", (ROOT / "client_p0c.py").read_text(encoding="utf-8"))
    img = (P0_TP1 / "image-id.txt").read_text(encoding="utf-8").strip()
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

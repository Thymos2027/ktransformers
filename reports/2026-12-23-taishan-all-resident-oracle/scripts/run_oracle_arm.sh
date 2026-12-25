#!/usr/bin/env bash
set -Eeo pipefail
TAG="${1:?usage: run_oracle_arm.sh <tag> [extra_env...]}"
shift 1 || true

WORK=/data/deploy/dsv4-all-resident-oracle-20261223
W4A8_SRC=/data/deploy/dsv4-w4a8-speed-20261221
CNAME="dsv4-oracle-${TAG}"
PORT="${PORT:-18087}"
TP_SIZE="${TP_SIZE:-1}"
CAPTURE_PROF="${CAPTURE_PROF:-0}"
LOGFILE="${WORK}/logs/server_${TAG}.log"
BENCHJSON="${WORK}/logs/bench_${TAG}.json"
BENCHLOG="${WORK}/logs/bench_${TAG}.log"

mkdir -p "${WORK}/logs" "${WORK}/prof_out"

cleanup() {
  sudo -n docker logs "${CNAME}" > "${LOGFILE}" 2>&1 || true
  sudo -n docker stop --timeout 60 "${CNAME}" >/dev/null 2>&1 || true
  sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT
sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true

DEV_ARGS=(--device=/dev/davinci2 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc)
if [ "${TP_SIZE}" = "2" ]; then
  DEV_ARGS+=(--device=/dev/davinci5)
fi

ENV_ARGS=(-e "TAG=${TAG}" -e "PORT=${PORT}" -e "TP_SIZE=${TP_SIZE}")
for kv in "$@"; do
  ENV_ARGS+=(-e "${kv}")
done

T_START=$(date +%s)
echo "=== [ORACLE ARM] Starting ${CNAME} (TP=${TP_SIZE}, PORT=${PORT}, extra=$*) ==="
sudo -n docker run -d --init --name "${CNAME}" --privileged --network host --shm-size 64g \
  "${DEV_ARGS[@]}" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /data/llm:/models:ro \
  -v /data/deploy/dsv4-20261104:/workspace:ro \
  -v /data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python:/opt/pypkg/kt_kernel:ro \
  -v /data/deploy/hcpre-aiv-gate-20261217:/opt/cut1:ro \
  -v /data/deploy/rope-aiv-gate-20261217:/opt/cut2:ro \
  -v /data/deploy/w8a8-gemv-gate-20261217:/opt/cut3:ro \
  -v "${W4A8_SRC}/cut4:/opt/cut4:ro" \
  -v "${W4A8_SRC}:/opt/w4a8_src:ro" \
  -v "${W4A8_SRC}/w4a8_cache:/opt/w4a8_cache_tp2:ro" \
  -v "${W4A8_SRC}/w4a8_cache_tp1:/opt/w4a8_cache_tp1:ro" \
  -v "${WORK}:/experiment" \
  "${ENV_ARGS[@]}" \
  --entrypoint /bin/bash dsv4-tp2-trial:20261111-kv-cap /experiment/scripts/launch_oracle.sh >/dev/null

READY=0
for i in $(seq 1 300); do
  if ! sudo -n docker ps --format '{{.Names}}' | grep -qx "${CNAME}"; then
    echo "=== [ORACLE ARM] Container exited prematurely! Tail log: ===" >&2
    sudo -n docker logs --tail 100 "${CNAME}" >&2 || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 3
done

if [ "${READY}" != "1" ]; then
  echo "=== [ORACLE ARM] Timed out waiting for /health ===" >&2
  sudo -n docker logs --tail 100 "${CNAME}" >&2 || true
  exit 1
fi

T_READY=$(date +%s)
STARTUP_S=$((T_READY - T_START))
echo "=== [ORACLE ARM] Ready in ${STARTUP_S}s; running benchmark ==="

PROF_FLAG=""
[ "${CAPTURE_PROF}" = "1" ] && PROF_FLAG="--capture-prof"

python3 -u "${WORK}/scripts/bench_oracle.py" \
  --url "http://127.0.0.1:${PORT}" \
  --arm "${TAG}" \
  --exp-dir "${WORK}" \
  --out-json "${BENCHJSON}" \
  ${PROF_FLAG} \
  2>&1 | tee "${BENCHLOG}"

sudo -n docker logs "${CNAME}" > "${LOGFILE}" 2>&1 || true
python3 - "${BENCHJSON}" "${LOGFILE}" "${STARTUP_S}" <<'PY'
import json, re, sys
from pathlib import Path
bp, lp, startup_s = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
data = json.loads(bp.read_text())
log = lp.read_text(errors="replace")
data["startup_s"] = startup_s
data["graph_false_count"] = len(re.findall(r"(?:cuda_graph|npu graph):\s*False", log))
data["npu_graph_true_count"] = len(re.findall(r"npu graph:\s*True", log))
data["oracle_routing_audit"] = re.findall(r"\[KT_ORACLE ROUTING READY\].*", log)
data["oracle_dispatch_audit"] = re.findall(r"\[KT_ORACLE PRE_DISPATCH AUDIT\].*", log)
data["w4a8_weight_src"] = sorted(set(re.findall(r"\[KT_RESIDENT_4BIT:w4a8\].*src=(\S+)", log)))
data["cpu_wrapper_loaded"] = ("load_weights(" in log and "KT_SIDE_STREAM" in log)
bp.write_text(json.dumps(data, indent=2))
print("[ORACLE AUDIT]", json.dumps({
    "arm": data["arm"],
    "startup_s": data["startup_s"],
    "graph_false_count": data["graph_false_count"],
    "oracle_routing_audit": data["oracle_routing_audit"],
    "oracle_dispatch_audit": data["oracle_dispatch_audit"][:4],
    "w4a8_weight_src": data["w4a8_weight_src"],
    "thermal": data["thermal"],
}, ensure_ascii=False))
PY
echo "=== [ORACLE ARM] ${TAG} COMPLETE ==="

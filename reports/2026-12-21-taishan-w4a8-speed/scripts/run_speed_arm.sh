#!/usr/bin/env bash
set -Eeo pipefail
TAG="${1:?usage: run_speed_arm.sh <tag> [extra_env...]}"
shift 1 || true
WORK=/data/deploy/dsv4-w4a8-speed-20261221
CNAME="dsv4-w4a8-spd-${TAG}"
PORT="${PORT:-18086}"
LOGFILE="${WORK}/logs/server_${TAG}.log"
BENCHJSON="${WORK}/logs/bench_${TAG}.json"
BENCHLOG="${WORK}/logs/bench_${TAG}.log"

mkdir -p "${WORK}/logs" "${WORK}/w4a8_cache"

cleanup() {
  sudo -n docker logs "${CNAME}" > "${LOGFILE}" 2>&1 || true
  sudo -n docker stop --timeout 60 "${CNAME}" >/dev/null 2>&1 || true
  sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT
sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true

ENV_ARGS=(-e "TAG=${TAG}" -e "PORT=${PORT}")
for kv in "$@"; do
  ENV_ARGS+=(-e "${kv}")
done

T_START=$(date +%s)
echo "=== [RUN_ARM] Starting ${CNAME} (PORT=${PORT}, extra=$*) ==="
sudo -n docker run -d --name "${CNAME}" --privileged --network host --shm-size 64g \
  --device=/dev/davinci2 --device=/dev/davinci5 --device=/dev/davinci_manager \
  --device=/dev/devmm_svm --device=/dev/hisi_hdc \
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
  -v "${WORK}:/experiment" \
  "${ENV_ARGS[@]}" \
  --entrypoint /bin/bash dsv4-tp2-trial:20261111-kv-cap /experiment/scripts/launch_w4a8_speed.sh >/dev/null

# Wait for /health
READY=0
for i in $(seq 1 360); do
  if ! sudo -n docker ps --format '{{.Names}}' | grep -qx "${CNAME}"; then
    echo "=== [RUN_ARM] Container exited prematurely! Tail log: ===" >&2
    sudo -n docker logs --tail 80 "${CNAME}" >&2 || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 3
done

if [ "${READY}" != "1" ]; then
  echo "=== [RUN_ARM] Timed out waiting for /health ===" >&2
  sudo -n docker logs --tail 80 "${CNAME}" >&2 || true
  exit 1
fi

T_READY=$(date +%s)
STARTUP_S=$((T_READY - T_START))
echo "=== [RUN_ARM] Ready in ${STARTUP_S}s; running benchmark ==="

python3 -u "${WORK}/scripts/bench_w4a8_speed.py" \
  --url "http://127.0.0.1:${PORT}" \
  --arm "${TAG}" \
  --out-json "${BENCHJSON}" \
  2>&1 | tee "${BENCHLOG}"

# Append startup_s and server log audit
sudo -n docker logs "${CNAME}" > "${LOGFILE}" 2>&1 || true
python3 - "${BENCHJSON}" "${LOGFILE}" "${STARTUP_S}" <<'PY'
import json, re, sys
from pathlib import Path
bp, lp, startup_s = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
data = json.loads(bp.read_text())
log = lp.read_text(errors="replace")
data["startup_s"] = startup_s
data["graph_false_count"] = len(re.findall(r"cuda_graph:\s*False", log))
acc = [float(m) for m in re.findall(r"accept length:\s*([\d.]+)", log)]
data["accept_len_samples"] = len(acc)
if acc:
    data["accept_len_max"] = round(max(acc), 4)
    data["accept_len_med"] = round(sorted(acc)[len(acc)//2], 4)
srcs = re.findall(r"\[KT_RESIDENT_4BIT:w4a8\].*src=(\S+)", log)
data["w4a8_weight_src"] = sorted(set(srcs))
kv_m = re.findall(r"KV Cache is allocated.*|max_total_num_tokens=(\d+)", log)
data["kv_notes"] = kv_m[-3:]
bp.write_text(json.dumps(data, indent=2))
print("[AUDIT]", json.dumps({k: data[k] for k in ("arm", "startup_s", "sanity_pass", "graph_false_count", "accept_len_med", "accept_len_max", "w4a8_weight_src", "thermal") if k in data}))
PY
echo "=== [RUN_ARM] ${TAG} COMPLETE ==="

#!/usr/bin/env bash
set -Eeo pipefail
ARM="${1:?usage: run_tp2_arm.sh <arm> [tag] [extra_env...]}"
TAG="${2:-$ARM}"
shift 2 || true
WORK=/data/deploy/dsv4-4bit-resident-20261220
CNAME="dsv4-4bit-tp2-${TAG}"
PORT=18084
LOGFILE="${WORK}/logs/server_${TAG}.log"

save_logs() {
  sudo docker logs "${CNAME}" > "${LOGFILE}" 2>&1 || true
}
cleanup() {
  save_logs
  sudo docker stop --timeout 60 "${CNAME}" >/dev/null 2>&1 || true
  sudo docker rm -f "${CNAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

sudo docker rm -f "${CNAME}" >/dev/null 2>&1 || true
ENV_ARGS=(-e "ARM=${ARM}" -e "PORT=${PORT}")
for kv in "$@"; do
  ENV_ARGS+=(-e "${kv}")
done

echo "=== [RUN_TP2_ARM] Starting ${CNAME} (ARM=${ARM} extra=$*) ==="
sudo docker run -d --name "${CNAME}" --privileged --network host --shm-size 64g \
  --device=/dev/davinci2 --device=/dev/davinci5 --device=/dev/davinci_manager \
  --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /data/llm:/models:ro \
  -v /data/deploy/dsv4-20261104:/workspace:ro \
  -v /data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python:/opt/pypkg/kt_kernel:ro \
  -v "${WORK}:/experiment" \
  "${ENV_ARGS[@]}" \
  --entrypoint /bin/bash dsv4-tp2-trial:20261111-kv-cap /experiment/scripts/launch_4bit_tp2.sh >/dev/null

t0=$(date +%s)
ready=0
for i in $(seq 1 240); do
  st=$(sudo docker inspect --format '{{.State.Status}}' "${CNAME}" 2>/dev/null || echo gone)
  if [ "${st}" != "running" ]; then
    echo "ERROR: container ${CNAME} exited early (status=${st})"
    save_logs
    grep -n -C 15 -E "Traceback|Exception|Error:|FAILED|OOM|SIG" "${LOGFILE}" | tail -n 80 || tail -n 80 "${LOGFILE}"
    exit 1
  fi
  if sudo docker logs --tail 20 "${CNAME}" 2>&1 | grep -q "kill_process_tree called"; then
    echo "ERROR: container ${CNAME} triggered kill_process_tree!"
    save_logs
    grep -n -C 18 -E "Traceback|Error:|OOM|OutOfMemory|ValueError|RuntimeError|AssertionError" "${LOGFILE}" | tail -n 100 || tail -n 100 "${LOGFILE}"
    exit 1
  fi
  if curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  if (( i % 10 == 0 )); then
    now=$(date +%s)
    echo "  waiting for health... $((now - t0))s elapsed"
    sudo docker logs --tail 2 "${CNAME}" 2>&1 | sed 's/^/    | /'
  fi
  sleep 5
done

if [ "${ready}" != "1" ]; then
  echo "ERROR: ${CNAME} timed out waiting for /health"
  save_logs
  tail -n 80 "${LOGFILE}" || true
  exit 1
fi

t_ready=$(date +%s)
echo "=== [RUN_TP2_ARM] ${CNAME} READY in $((t_ready - t0))s ==="
npu-smi info | head -n 22
python3 -u "${WORK}/scripts/bench_4bit_tp2.py" \
  --url "http://127.0.0.1:${PORT}" --arm "${TAG}" \
  --out-json "${WORK}/logs/bench_${TAG}.json"
save_logs
echo "=== [RUN_TP2_ARM] ${CNAME} BENCH COMPLETE ==="

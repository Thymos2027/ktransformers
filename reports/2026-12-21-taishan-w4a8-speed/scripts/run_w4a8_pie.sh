#!/usr/bin/env bash
set -Eeo pipefail
WORK=/data/deploy/dsv4-w4a8-speed-20261221
CNAME="dsv4-w4a8-pie"
PORT=18086
LOGFILE="${WORK}/logs/server_w4a8_pie.log"

mkdir -p "${WORK}/logs" "${WORK}/prof_out"
rm -rf "${WORK}/prof_out/w4a8_b1_1k" "${WORK}/prof_out/w4a8_b8_1k"

cleanup() {
  sudo -n docker logs "${CNAME}" > "${LOGFILE}" 2>&1 || true
  sudo -n docker stop --timeout 60 "${CNAME}" >/dev/null 2>&1 || true
  sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT
sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true

echo "=== [W4A8-PIE] Starting ${CNAME} ==="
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
  -e TAG="w4a8_pie" \
  -e PORT="${PORT}" \
  -e K_EXP=160 \
  -e CTX=32768 \
  -e MEM_FRAC=0.87 \
  -e SWA_RATIO=0.1 \
  -e PREFILL_STREAM=0 \
  -e ENABLE_MTP=0 \
  -e ENABLE_OPS123=0 \
  -e KT_W4A8_SAVE_CACHE=0 \
  -e KT_NPU_GRAPH_PROF=1 \
  -e MAX_RUNNING=8 \
  -e GRAPH_BS="1 2 4 8" \
  -e COALESCE_TARGET_BS=8 \
  --entrypoint /bin/bash dsv4-tp2-trial:20261111-kv-cap /experiment/scripts/launch_w4a8_speed.sh >/dev/null

python3 -u "${WORK}/scripts/bench_w4a8_prof.py" "${WORK}"
echo "=== [W4A8-PIE] COMPLETE ==="

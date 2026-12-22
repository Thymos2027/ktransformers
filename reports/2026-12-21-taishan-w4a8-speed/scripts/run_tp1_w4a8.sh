#!/usr/bin/env bash
# Track 3: Single-Card (TP=1, NPU 2 only) W4A8-SSZ Extreme Unleash
# Runs K=72 (golden all-rounder: 60.08% hit rate vs W8A8 K=32 12.86%, ~8.3 GiB free for 32K + B=8!)
# Saves TP1 W4A8 disk cache to /experiment/w4a8_cache_tp1, then optionally probes K=80 (63.46% hit rate).
set -Eeo pipefail
WORK=/data/deploy/dsv4-w4a8-speed-20261221
PORT=18087

run_tp1_arm() {
  local ARM="$1"
  local K_EXP="$2"
  local MEM_FRAC="$3"
  local PREFILL_STREAM="$4"
  local SAVE_CACHE="$5"
  local CNAME="dsv4-w4a8-${ARM}"
  local OUT_JSON="${WORK}/logs/${ARM}.json"
  local SRV_LOG="${WORK}/logs/${ARM}_server.log"

  sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
  echo "=== [TRACK 3] Starting ${ARM} (TP=1, NPU 2 only, K=${K_EXP}, MF=${MEM_FRAC}, STREAM=${PREFILL_STREAM}) at $(date) ==="

  sudo -n docker run -d --name "${CNAME}" --privileged --network host --shm-size 64g \
    --device=/dev/davinci2 --device=/dev/davinci_manager \
    --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
    -v /data/llm:/models:ro \
    -v /data/deploy/dsv4-20261104:/workspace:ro \
    -v /data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python:/opt/pypkg/kt_kernel:ro \
    -v "${WORK}:/experiment" \
    -e TAG="${ARM}" \
    -e PORT="${PORT}" \
    -e K_EXP="${K_EXP}" \
    -e CTX=32768 \
    -e MEM_FRAC="${MEM_FRAC}" \
    -e SWA_RATIO=0.1 \
    -e PREFILL_STREAM="${PREFILL_STREAM}" \
    -e KT_PREFILL_W4A8_SPLIT="${PREFILL_STREAM}" \
    -e KT_W4A8_SAVE_CACHE="${SAVE_CACHE}" \
    -e MAX_RUNNING=8 \
    -e GRAPH_BS="1 2 4 8" \
    -e COALESCE_TARGET_BS=8 \
    --entrypoint /bin/bash dsv4-tp2-trial:20261111-kv-cap /experiment/scripts/launch_tp1_w4a8.sh >/dev/null

  local t0=$(date +%s)
  local ready=0
  for i in $(seq 1 300); do
    if ! sudo -n docker ps --format '{{.Names}}' | grep -qx "${CNAME}"; then
      echo "[ERROR] Container ${CNAME} exited early!"
      break
    fi
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 5
  done
  local t1=$(date +%s)
  echo "[${ARM}] ready=${ready} startup=$((t1 - t0))s"

  if [ "${ready}" = "1" ]; then
    python3 -u "${WORK}/scripts/bench_tp1_w4a8.py" \
      --url "http://127.0.0.1:${PORT}" \
      --arm "${ARM}" \
      --out-json "${OUT_JSON}" 2>&1 | tee "${WORK}/logs/${ARM}_bench.log" || true
  fi

  sudo -n docker logs "${CNAME}" > "${SRV_LOG}" 2>&1 || true
  sudo -n docker stop --timeout 60 "${CNAME}" >/dev/null 2>&1 || true
  sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
  echo "=== [TRACK 3] Finished ${ARM} at $(date) ==="
  npu-smi info | grep -E '910B4|No running' || true
}

# Arm TP1-A: K=72 golden all-rounder (60.08% hit rate, ~8.3 GiB free, full 32K + B=8 + saves TP1 cache)
run_tp1_arm "tp1_w4a8_k72_32k" 72 0.88 0 1

# Arm TP1-B: K=80 capacity limit check (63.46% hit rate, ~4.2 GiB free, 32K B=1/2/4/8)
run_tp1_arm "tp1_w4a8_k80_32k" 80 0.90 0 0

#!/usr/bin/env bash
set -Eeo pipefail
WORK=/data/deploy/dsv4-w4a8-speed-20261221
PORT=18086

run_arm4_gpqa_nonthink() {
  local OUTDIR="${WORK}/eval_arm4_gpqa_nonthink"
  local CNAME="dsv4-w4a8-eval-arm4-nt"
  mkdir -p "${OUTDIR}"
  cp -a /data/deploy/think-high-eval-20261220-v1/hmmt_feb_2026.jsonl "${OUTDIR}/"
  sed -e "s|http://127.0.0.1:18082|http://127.0.0.1:${PORT}|g" \
      -e "s|concurrency=16|concurrency=4|g" \
    /data/deploy/think-high-eval-20261220-v1/eval_think_high.py > "${OUTDIR}/eval_think_high.py"

  sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
  echo "=== [TRACK 1C] Starting Arm 4 Full-Stack GPQA Non-Think (198-q, c=4 MTP2-active) at $(date) ==="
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
    -e TAG="arm4_gpqa_nonthink" \
    -e PORT="${PORT}" \
    -e K_EXP=160 \
    -e CTX=32768 \
    -e MEM_FRAC=0.90 \
    -e SWA_RATIO=0.1 \
    -e PREFILL_STREAM=1 \
    -e KT_PREFILL_W4A8_SPLIT=1 \
    -e ENABLE_MTP=1 \
    -e ADAPTIVE_CFG=/experiment/scripts/adaptive_b4_s2.json \
    -e ENABLE_OPS123=1 \
    -e KT_W4A8_SAVE_CACHE=0 \
    -e MAX_RUNNING=8 \
    -e GRAPH_BS="1 2 4 8" \
    -e COALESCE_TARGET_BS=1 \
    --entrypoint /bin/bash dsv4-tp2-trial:20261111-kv-cap /experiment/scripts/launch_w4a8_speed.sh >/dev/null

  python3 -u "${OUTDIR}/eval_think_high.py" "${OUTDIR}" "${CNAME}" "gpqa_nonthink" 2>&1 | tee "${OUTDIR}/eval.log" || true
  sudo -n docker logs "${CNAME}" > "${OUTDIR}/server.log" 2>&1 || true
  sudo -n docker stop --timeout 60 "${CNAME}" >/dev/null 2>&1 || true
  sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
  echo "=== [TRACK 1C] Done at $(date) ==="
}

run_longcot_64k() {
  local OUTDIR="${WORK}/eval_w4a8_longcot_64k"
  local CNAME="dsv4-w4a8-eval-longcot64k"
  mkdir -p "${OUTDIR}"
  cp -a /data/deploy/think-high-eval-20261220-v1/hmmt_feb_2026.jsonl "${OUTDIR}/"
  sed "s|http://127.0.0.1:18082|http://127.0.0.1:${PORT}|g" \
    /data/deploy/think-high-eval-20261220-v1/eval_think_high.py > "${OUTDIR}/eval_think_high.py"
  cp -a "${WORK}/scripts/eval_w4a8_longcot_64k.py" "${OUTDIR}/eval_w4a8_longcot_64k.py"

  sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
  echo "=== [TRACK 1A+1B] Starting W4A8 Long-CoT 64K (GPQA-25 + HMMT-33 32K/64K) at $(date) ==="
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
    -e TAG="w4a8_longcot_64k" \
    -e PORT="${PORT}" \
    -e K_EXP=160 \
    -e CTX=67584 \
    -e MEM_FRAC=0.84 \
    -e SWA_RATIO=0.1 \
    -e PREFILL_STREAM=0 \
    -e ENABLE_MTP=0 \
    -e ENABLE_OPS123=0 \
    -e KT_W4A8_SAVE_CACHE=0 \
    -e MAX_RUNNING=8 \
    -e GRAPH_BS="1 2 4 8" \
    -e COALESCE_TARGET_BS=1 \
    --entrypoint /bin/bash dsv4-tp2-trial:20261111-kv-cap /experiment/scripts/launch_w4a8_speed.sh >/dev/null

  python3 -u "${OUTDIR}/eval_w4a8_longcot_64k.py" "${OUTDIR}" "${CNAME}" 2>&1 | tee "${OUTDIR}/eval.log" || true
  sudo -n docker logs "${CNAME}" > "${OUTDIR}/server.log" 2>&1 || true
  sudo -n docker stop --timeout 60 "${CNAME}" >/dev/null 2>&1 || true
  sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
  echo "=== [TRACK 1A+1B] Done at $(date) ==="
  npu-smi info | grep -E '910B4|No running' || true
}

run_arm4_gpqa_nonthink
run_longcot_64k

#!/usr/bin/env bash
set -Eeo pipefail
WORK=/data/deploy/dsv4-w4a8-speed-20261221
OUTDIR="${WORK}/eval_gpqa_think_w4a8_pc_ssz_k160"
CNAME="dsv4-w4a8-eval-gpqa-think"
PORT=18086
LOGFILE="${OUTDIR}/server.log"

mkdir -p "${OUTDIR}"
cp -a /data/deploy/think-high-eval-20261220-v1/hmmt_feb_2026.jsonl "${OUTDIR}/"
sed "s|http://127.0.0.1:18082|http://127.0.0.1:${PORT}|g" \
  /data/deploy/think-high-eval-20261220-v1/eval_think_high.py > "${OUTDIR}/eval_think_high.py"

cleanup() {
  sudo -n docker logs "${CNAME}" > "${LOGFILE}" 2>&1 || true
  sudo -n docker stop --timeout 60 "${CNAME}" >/dev/null 2>&1 || true
  sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
  echo "=== [GPQA-THINK-W4A8] Cleanup done at $(date) ==="
  npu-smi info | grep -E '910B4|No running' || true
}
trap cleanup EXIT
sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true

echo "=== [GPQA-THINK-W4A8] Starting ${CNAME} at $(date) ==="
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
  -e TAG="gpqa_think_w4a8_k160" \
  -e PORT="${PORT}" \
  -e K_EXP=160 \
  -e CTX=32768 \
  -e MEM_FRAC=0.87 \
  -e SWA_RATIO=0.1 \
  -e PREFILL_STREAM=0 \
  -e ENABLE_MTP=0 \
  -e ENABLE_OPS123=0 \
  -e KT_W4A8_SAVE_CACHE=0 \
  -e MAX_RUNNING=16 \
  -e GRAPH_BS="1 2 4 8 16" \
  -e COALESCE_TARGET_BS=1 \
  --entrypoint /bin/bash dsv4-tp2-trial:20261111-kv-cap /experiment/scripts/launch_w4a8_speed.sh >/dev/null

python3 -u "${OUTDIR}/eval_think_high.py" "${OUTDIR}" "${CNAME}" "gpqa_think" 2>&1 | tee "${OUTDIR}/eval.log"

echo "=== [GPQA-THINK-W4A8] COMPLETE at $(date) ==="
cat "${OUTDIR}/eval-summary.json"

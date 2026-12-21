#!/usr/bin/env bash
set -Eeo pipefail
ARM="${1:?usage: run_eval_arm.sh <arm> <tag> <stages> [extra_env...]}"
TAG="${2:?}"
STAGES="${3:?}"
shift 3 || true
WORK=/data/deploy/dsv4-4bit-resident-20261220
OUTDIR="${WORK}/eval_${TAG}"
CNAME="dsv4-4bit-eval-${TAG}"
PORT=18084
LOGFILE="${OUTDIR}/server.log"

mkdir -p "${OUTDIR}"
cp -a /data/deploy/think-high-eval-20261220-v1/hmmt_feb_2026.jsonl "${OUTDIR}/"
sed 's|http://127.0.0.1:18082|http://127.0.0.1:18084|g' \
  /data/deploy/think-high-eval-20261220-v1/eval_think_high.py > "${OUTDIR}/eval_think_high.py"

cleanup() {
  sudo docker logs "${CNAME}" > "${LOGFILE}" 2>&1 || true
  sudo docker stop --timeout 60 "${CNAME}" >/dev/null 2>&1 || true
  sudo docker rm -f "${CNAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT
sudo docker rm -f "${CNAME}" >/dev/null 2>&1 || true

ENV_ARGS=(-e "ARM=${ARM}" -e "PORT=${PORT}")
for kv in "$@"; do
  ENV_ARGS+=(-e "${kv}")
done

echo "=== [EVAL_ARM] Starting ${CNAME} (ARM=${ARM} STAGES=${STAGES} extra=$*) ==="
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

python3 -u "${OUTDIR}/eval_think_high.py" "${OUTDIR}" "${CNAME}" "${STAGES}" 2>&1 | tee "${OUTDIR}/eval.log"
echo "=== [EVAL_ARM] ${CNAME} COMPLETE ==="
cat "${OUTDIR}/eval-summary.json"

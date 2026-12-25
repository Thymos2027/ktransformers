#!/usr/bin/env bash
set -Eeo pipefail
TAG="${1:?usage: run_balance_arm.sh <tag> <oracle_mode:0|1> <overlap_shared:0|1> [prof_splits]}"
ORACLE_MODE="${2:-0}"
OVERLAP_SHARED="${3:-1}"
PROF_SPLITS="${4:-6,4,3,2,1,0}"

WORK=/data/deploy/dsv4-cpu-npu-balance-20261223
W4A8_SRC=/data/deploy/dsv4-w4a8-speed-20261221
CNAME="dsv4-bal-${TAG}"
PORT="${PORT:-18088}"
LOGFILE="${WORK}/logs/server_${TAG}.log"
BENCHJSON="${WORK}/logs/bench_${TAG}.json"
BENCHLOG="${WORK}/logs/bench_${TAG}.log"

mkdir -p "${WORK}/logs" "${WORK}/prof_out"

cleanup() {
  sudo -n docker logs "${CNAME}" > "${LOGFILE}" 2>&1 || true
  sudo -n docker stop --timeout 60 "${CNAME}" >/dev/null 2>&1 || true
  sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
rm -f "${WORK}/split_cfg.json" "${WORK}/prof_arm.json"
}
trap cleanup EXIT
sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
rm -f "${WORK}/split_cfg.json" "${WORK}/prof_arm.json"

T_START=$(date +%s)
echo "=== [BAL ARM] Starting ${CNAME} (ORACLE=${ORACLE_MODE}, OVERLAP=${OVERLAP_SHARED}, PORT=${PORT}) ==="
sudo -n docker run -d --init --name "${CNAME}" --privileged --network host --shm-size 64g \
  --device=/dev/davinci2 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /data/llm:/models:ro \
  -v /data/deploy/dsv4-20261104:/workspace:ro \
  -v /data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python:/opt/pypkg/kt_kernel:ro \
  -v "${W4A8_SRC}/cut4:/opt/cut4:ro" \
  -v "${W4A8_SRC}:/opt/w4a8_src:ro" \
  -v "${WORK}:/experiment" \
  -e "TAG=${TAG}" -e "PORT=${PORT}" -e "ORACLE_MODE=${ORACLE_MODE}" -e "OVERLAP_SHARED=${OVERLAP_SHARED}" \
  --entrypoint /bin/bash dsv4-tp2-trial:20261111-kv-cap /experiment/scripts/launch_balance.sh >/dev/null

READY=0
for i in $(seq 1 300); do
  if ! sudo -n docker ps --format '{{.Names}}' | grep -qx "${CNAME}"; then
    echo "=== [BAL ARM] Container exited prematurely! Tail log: ===" >&2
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
  echo "=== [BAL ARM] Timed out waiting for /health ===" >&2
  sudo -n docker logs --tail 100 "${CNAME}" >&2 || true
  exit 1
fi

T_READY=$(date +%s)
STARTUP_S=$((T_READY - T_START))
echo "=== [BAL ARM] Ready in ${STARTUP_S}s; running sweep ==="

ORACLE_FLAG=""
[ "${ORACLE_MODE}" = "1" ] && ORACLE_FLAG="--oracle-only"

python3 -u "${WORK}/scripts/bench_balance.py" \
  --url "http://127.0.0.1:${PORT}" \
  --arm "${TAG}" \
  --exp-dir "${WORK}" \
  --out-json "${BENCHJSON}" \
  --prof-splits "${PROF_SPLITS}" \
  ${ORACLE_FLAG} \
  2>&1 | tee "${BENCHLOG}"

sudo -n docker logs "${CNAME}" > "${LOGFILE}" 2>&1 || true
python3 - "${BENCHJSON}" "${LOGFILE}" "${STARTUP_S}" <<'PY'
import json, re, sys
from pathlib import Path
bp, lp, startup_s = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
data = json.loads(bp.read_text())
log = lp.read_text(errors="replace")
data["startup_s"] = startup_s
data["decode_graph_false_count"] = len(re.findall(r"Decode batch.*(?:cuda_graph|npu graph):\s*False", log))
data["decode_npu_graph_true_count"] = len(re.findall(r"Decode batch.*npu graph:\s*True", log))
data["split_applied_logs"] = re.findall(r"\[KT_SPLIT APPLIED\].*", log)
data["split_audit_count"] = len(re.findall(r"\[KT_SPLIT AUDIT\]|\[KT_ORACLE PRE_DISPATCH AUDIT\]", log))
data["shared_overlap_audit"] = re.findall(r"\[KT_SHARED_OVERLAP AUDIT\].*", log)[:4]
data["fast_cb_audit_count"] = len(re.findall(r"\[KT FAST CB AUDIT\].*direct_cpp=True", log))
bp.write_text(json.dumps(data, indent=2))
print("[BAL AUDIT]", json.dumps({
    "arm": data["arm"],
    "startup_s": data["startup_s"],
    "decode_graph_false_count": data["decode_graph_false_count"],
    "decode_npu_graph_true_count": data["decode_npu_graph_true_count"],
    "split_applied": len(data["split_applied_logs"]),
    "split_audit_count": data["split_audit_count"],
    "fast_cb_audit_count": data["fast_cb_audit_count"],
    "shared_overlap_audit": data["shared_overlap_audit"][:2],
    "thermal": data["thermal"],
}, ensure_ascii=False))
PY
echo "=== [BAL ARM] ${TAG} COMPLETE ==="

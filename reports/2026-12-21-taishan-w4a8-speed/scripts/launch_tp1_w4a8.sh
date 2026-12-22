#!/usr/bin/env bash
# Single-Card (TP=1, NPU 2 only) W4A8-SSZ Resident Experts Launcher (Track 3).
# Unlocks K=80/88/96 resident experts on a single 64 GiB 910B4-1 (vs W8A8 limit K=32 / 32K K=28).
set -Eeo pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/experiment/sglang
export DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p "${DSV4_LOG_DIR}" /experiment/w4a8_cache_tp1

TAG="${TAG:-tp1_w4a8_k88}"
PORT="${PORT:-18087}"
K_EXP="${K_EXP:-88}"
CTX="${CTX:-32768}"
MEM_FRAC="${MEM_FRAC:-0.86}"
SWA_RATIO="${SWA_RATIO:-0.1}"
PREFILL_STREAM="${PREFILL_STREAM:-0}"
KT_PLACEMENT="${KT_PLACEMENT:-frequency}"
KT_FREQ_PATH="${KT_FREQ_PATH:-/experiment/dsv4_routing_freq.pt}"
MAX_RUNNING="${MAX_RUNNING:-8}"
GRAPH_BS="${GRAPH_BS:-1 2 4 8}"
COALESCE_TARGET_BS="${COALESCE_TARGET_BS:-8}"
COALESCE_MS="${COALESCE_MS:-30.0}"

export KT_RESIDENT_4BIT_MODE="${KT_RESIDENT_4BIT_MODE:-w4a8}"
export KT_W4A8_GROUP_SIZE="${KT_W4A8_GROUP_SIZE:-0}"
export KT_W4A8_QUANT_MODE="${KT_W4A8_QUANT_MODE:-ssz}"
export KT_W4A8_QMAX="${KT_W4A8_QMAX:-7}"
export KT_W4A8_QUANT_CHUNK="${KT_W4A8_QUANT_CHUNK:-16}"
export KT_W4A8_CACHE_DIR="/experiment/w4a8_cache_tp1"
export KT_W4A8_SAVE_CACHE="${KT_W4A8_SAVE_CACHE:-1}"

export TASK_QUEUE_ENABLE=1
export SGLANG_SET_CPU_AFFINITY=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/opt/pypkg:/experiment/sglang/python:/experiment:/experiment/cut4:${PYTHONPATH:-}"
ulimit -n 65536

export ASCEND_RT_VISIBLE_DEVICES=0
export KT_SIDE_STREAM=1
export KT_SHARED_EXPERTS_STREAM=0
export KT_MXFP4_DEPOOL=1
export KT_MXFP4_GGUF_DEDUP=1
export KT_PREFILL_STREAM_CKPT="${DSV4_MODEL_PATH}"
export KT_MXFP4_CKPT="${DSV4_NATIVE_CKPT}"
export KT_MXFP4_OP_DIR="${KTRANSFORMERS_REPO}/kt-kernel/tools/ascendc_mxfp4"
export KT_MXFP4_SO_DIR=/experiment/mxfp4-kernel
export KT_GGUF_TEMPLATE="${DSV4_GGUF_TEMPLATE}"
export KT_DECODE_RESIDENCY=0
export KT_DECODE_FAST_CB=1
export KT_OVERLAP_SHARED_EXPERTS=1
export KT_MOE_SMALL_BATCH_NEON=1
export KT_DSV4_FAST_GRAPH_META=1

unset KT_NPU_EXPERIMENTAL_TP2 KT_NPU_EXPERIMENTAL_EP2 KT_NPU_EXPERIMENTAL_PP2

if [ "${PREFILL_STREAM}" = "1" ]; then
  export KT_PREFILL_STREAM=1
  export KT_PREFILL_OPT=1
  export KT_PREFILL_SKIP_RESIDENT=0
  export KT_PREFILL_W4A8_SPLIT="${KT_PREFILL_W4A8_SPLIT:-1}"
  export KT_DYNAMIC_RESIDENT=0
  export KT_DYNAMIC_RESIDENT_GUARD=0
  export KT_PREFILL_RING_DEPTH=4
  export KT_PREFILL_STREAM_THRESHOLD=640
  export KT_STREAM_WARMUP=0
  export KT_HOT_TAIL_TOKENS=0
  export KT_MXFP4_PREFETCH=1
  export KT_MXFP4_BLK_KERNEL=1
  export KT_PREFILL_OPT_BLOCKDIM=40
  export KT_PREFILL_OPT_COPY_THREADS=24
  export KT_PREFILL_OPT_USE_NT=1
  export KT_PREFILL_OPT_NUMA_PAIR="2,3"
  export KT_PREFILL_OPT_CHUNK=8
else
  export KT_PREFILL_STREAM=0
  export KT_PREFILL_OPT=0
  export KT_PREFILL_SKIP_RESIDENT=0
  export KT_PREFILL_W4A8_SPLIT=0
  export KT_DYNAMIC_RESIDENT=0
  export KT_DYNAMIC_RESIDENT_GUARD=0
fi

export KT_COALESCE_CFG_PATH="/experiment/coalesce_cfg_${TAG}.json"
printf '{"coalesce_ms": %s, "target_bs": %s}\n' "${COALESCE_MS}" "${COALESCE_TARGET_BS}" > "${KT_COALESCE_CFG_PATH}"

EXTRA_ARGS=()
if [ "${KT_PLACEMENT}" = "frequency" ] && [ -n "${KT_FREQ_PATH}" ]; then
  EXTRA_ARGS+=(--kt-expert-placement-strategy frequency --kt-activation-freq-path "${KT_FREQ_PATH}")
fi

echo "[TP1-W4A8 LAUNCH] TAG=${TAG} MODE=${KT_RESIDENT_4BIT_MODE} K=${K_EXP} STREAM=${PREFILL_STREAM} SPLIT=${KT_PREFILL_W4A8_SPLIT:-0} CTX=${CTX} MF=${MEM_FRAC} PORT=${PORT}"

exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size 1 --expert-parallel-size 1 \
  --pp-size 1 --data-parallel-size 1 \
  --moe-a2a-backend none --page-size 128 --quantization compressed-tensors \
  --disable-shared-experts-fusion --dtype bfloat16 --trust-remote-code \
  --disable-radix-cache --mem-fraction-static "${MEM_FRAC}" \
  --context-length "${CTX}" --max-prefill-tokens 16384 --chunked-prefill-size 8192 \
  --swa-full-tokens-ratio "${SWA_RATIO}" \
  --random-seed 20261111 --watchdog-timeout 3600 \
  --kt-method LLAMAFILE --kt-num-gpu-experts "${K_EXP}" \
  --kt-weight-path "${DSV4_GGUF_TEMPLATE}" \
  --kt-threadpool-count 4 --kt-cpuinfer 96 \
  --max-running-requests "${MAX_RUNNING}" --cuda-graph-bs-decode ${GRAPH_BS} \
  --enable-metrics --stream-interval 1 --decode-log-interval 10 \
  --host 127.0.0.1 --port "${PORT}" \
  "${EXTRA_ARGS[@]}"

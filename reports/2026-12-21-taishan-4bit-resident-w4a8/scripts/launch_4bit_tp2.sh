#!/usr/bin/env bash
# Isolated TP=2 SGLang+KT launcher for Scheme 1 (W4A8) & Scheme 2 (MXFP4) & W8A8 baseline.
# Supports PREFILL_STREAM=1 (NUMA STNP + libmxfp4fast), KT_PLACEMENT=frequency,
# separate w13/w2 group sizes, SSZ calibration, and K_OVERRIDE up to 176.
set -Eeo pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/experiment/sglang
export DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p "${DSV4_LOG_DIR}" /experiment/w4a8_cache

ARM="${ARM:-w4a8_k160}"
PORT="${PORT:-18084}"
CTX="${CTX:-32768}"
MEM_FRAC="${MEM_FRAC:-0.84}"
PREFILL_STREAM="${PREFILL_STREAM:-1}"
KT_PLACEMENT="${KT_PLACEMENT:-prefix}"
KT_FREQ_PATH="${KT_FREQ_PATH:-}"

case "${ARM}" in
  w8a8_k64)
    export KT_RESIDENT_4BIT_MODE=off
    K_EXP="${K_OVERRIDE:-64}"
    export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
    ;;
  w4a8_k128|w4a8_k144|w4a8_k152|w4a8_k160|w4a8_k168|w4a8_k176)
    export KT_RESIDENT_4BIT_MODE=w4a8
    export KT_W4A8_GROUP_SIZE="${KT_W4A8_GROUP_SIZE:-0}"
    export KT_W4A8_QUANT_MODE="${KT_W4A8_QUANT_MODE:-ssz}"
    export KT_W4A8_QMAX="${KT_W4A8_QMAX:-7}"
    export KT_W4A8_QUANT_CHUNK="${KT_W4A8_QUANT_CHUNK:-32}"
    export KT_W4A8_CACHE_DIR="/experiment/w4a8_cache"
    K_EXP="${K_OVERRIDE:-${ARM#w4a8_k}}"
    export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
    ;;
  mxfp4_k128|mxfp4_k160)
    export KT_RESIDENT_4BIT_MODE=mxfp4
    export KT_MXFP4_ACTIVE_SO="/experiment/mxfp4-kernel/libmxfp4active.so"
    export KT_MXFP4_BF16_SCALE="${KT_MXFP4_BF16_SCALE:-1}"
    export KT_MXFP4_ACTIVE_BLOCKDIM="${KT_MXFP4_ACTIVE_BLOCKDIM:-40}"
    K_EXP="${K_OVERRIDE:-${ARM#mxfp4_k}}"
    export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-0}"
    ;;
  *)
    echo "Unknown ARM=${ARM}" >&2
    exit 2
    ;;
esac

CTX="${CTX_OVERRIDE:-${CTX}}"
MEM_FRAC="${MEM_FRAC_OVERRIDE:-${MEM_FRAC}}"

export HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=180
export SGLANG_SET_CPU_AFFINITY=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/opt/pypkg:/experiment/sglang/python:/experiment:${PYTHONPATH:-}"
ulimit -n 65536

export ASCEND_RT_VISIBLE_DEVICES=0,1
export KT_NPU_EXPERIMENTAL_TP2=1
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
export KT_SKIP_R1_ZERO_ADD=1
export KT_OVERLAP_SHARED_EXPERTS=1
export KT_MOE_SMALL_BATCH_NEON=1
export KT_DSV4_FAST_GRAPH_META=1

if [ "${PREFILL_STREAM}" = "1" ]; then
  # Validated dual-4way-matrix streaming prefill stack.
  # CRITICAL: keep KT_PREFILL_SKIP_RESIDENT=0 and KT_DYNAMIC_RESIDENT=0 when 4-bit resident mode is on
  # so W4A8 resident weights are never treated as W8A8 NZ tensors.
  export KT_PREFILL_STREAM=1
  export KT_PREFILL_OPT=1
  export KT_PREFILL_SKIP_RESIDENT=0
  export KT_DYNAMIC_RESIDENT=0
  export KT_DYNAMIC_RESIDENT_GUARD=0
  export KT_PREFILL_RING_DEPTH=4
  export KT_PREFILL_STREAM_THRESHOLD="${KT_PREFILL_STREAM_THRESHOLD:-640}"
  export KT_STREAM_WARMUP=0
  export KT_HOT_TAIL_TOKENS=0
  export KT_MXFP4_PREFETCH=1
  export KT_MXFP4_BLK_KERNEL=1
  export KT_PREFILL_OPT_BLOCKDIM=40
  export KT_PREFILL_OPT_COPY_THREADS=20
  export KT_PREFILL_OPT_USE_NT=1
  export KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"
  export KT_MXFP4_COPY_THREADS=20
  export KT_PREFILL_OPT_CHUNK=8
else
  export KT_PREFILL_STREAM=0
  export KT_PREFILL_OPT=0
  export KT_PREFILL_SKIP_RESIDENT=0
  export KT_DYNAMIC_RESIDENT=0
  export KT_DYNAMIC_RESIDENT_GUARD=0
fi

export KT_COALESCE_CFG_PATH="/experiment/coalesce_cfg_${ARM}.json"
printf '{"coalesce_ms": 30.0, "target_bs": 1}\n' > "${KT_COALESCE_CFG_PATH}"

EXTRA_ARGS=()
if [ "${KT_PLACEMENT}" = "frequency" ] && [ -n "${KT_FREQ_PATH}" ]; then
  EXTRA_ARGS+=(--kt-expert-placement-strategy frequency --kt-activation-freq-path "${KT_FREQ_PATH}")
fi

echo "[4BIT-TP2 LAUNCH] ARM=${ARM} MODE=${KT_RESIDENT_4BIT_MODE} K=${K_EXP} G=${KT_W4A8_GROUP_SIZE:-0} QMODE=${KT_W4A8_QUANT_MODE:-none} PLACEMENT=${KT_PLACEMENT} STREAM_PF=${PREFILL_STREAM} CTX=${CTX} MF=${MEM_FRAC} PORT=${PORT}"

exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size 2 --expert-parallel-size 1 \
  --pp-size 1 --data-parallel-size 1 \
  --moe-a2a-backend none --page-size 128 --quantization compressed-tensors \
  --disable-shared-experts-fusion --dtype bfloat16 --trust-remote-code \
  --disable-radix-cache --mem-fraction-static "${MEM_FRAC}" \
  --context-length "${CTX}" --max-prefill-tokens 16384 --chunked-prefill-size 8192 \
  --swa-full-tokens-ratio 0.1 \
  --random-seed 20261111 --watchdog-timeout 3600 \
  --kt-method LLAMAFILE --kt-num-gpu-experts "${K_EXP}" \
  --kt-weight-path "${DSV4_GGUF_TEMPLATE}" \
  --kt-threadpool-count 4 --kt-cpuinfer 96 \
  --max-running-requests 16 --cuda-graph-bs-decode 1 2 4 8 16 \
  --enable-metrics --stream-interval 1 --decode-log-interval 10 \
  --dist-init-addr 127.0.0.1:29504 --host 127.0.0.1 --port "${PORT}" \
  "${EXTRA_ARGS[@]}"


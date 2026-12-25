#!/usr/bin/env bash
set -Eeo pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/experiment/sglang
export DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p "${DSV4_LOG_DIR}" /experiment/prof_out

TAG="${TAG:-bal_ov1}"
PORT="${PORT:-18088}"
ORACLE_MODE="${ORACLE_MODE:-0}"             # 0 = real KT 7-point sweep | 1 = Point H Oracle
OVERLAP_SHARED="${OVERLAP_SHARED:-1}"       # 1 = production KT overlap | 0 = sequential Shared (matched to Oracle)
MEM_FRAC="${MEM_FRAC:-0.84}"

export ASCEND_RT_VISIBLE_DEVICES=0
unset KT_NPU_EXPERIMENTAL_TP2 KT_NPU_EXPERIMENTAL_EP2 KT_SKIP_R1_ZERO_ADD
export SGLANG_SET_CPU_AFFINITY=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export PYTHONPATH="/opt/pypkg:/experiment/sglang/python:/opt/w4a8_src:/opt/cut4:${PYTHONPATH:-}"
ulimit -n 65536

export KT_NPU_GRAPH_PROF=1
export KT_RESIDENT_4BIT_MODE=off
export KT_DSV4_FAST_GRAPH_META=1
export KT_PREFILL_STREAM=0
export KT_PREFILL_OPT=0
export KT_DYNAMIC_RESIDENT=0
export KT_DYNAMIC_RESIDENT_GUARD=0
export KT_DECODE_RESIDENCY=0

# Standard CANN ops (no Ascend C Cut #1-#4) so baseline matches 12-16 TP1 pie & 12-23 TP1 W8A8 Oracle
export KT_HCPRE_AIV=0
export KT_ROPE_STEP_CACHE=0
export KT_FUSED_QNORM_ROPE_AIV=0
export KT_W8A8_NZ_GEMV=0
export KT_BF16_QKV_CUBE=0
export KT_FUSED_MASK_ROUTE_AIV=0

if [ "${ORACLE_MODE}" = "1" ]; then
  export KT_ALL_RESIDENT_ORACLE=1
  export KT_SPLIT_BALANCE_MODE=0
  export KT_SIDE_STREAM=0
  export KT_DECODE_FAST_CB=0
  export KT_OVERLAP_SHARED_EXPERTS=0
  export KT_MOE_SMALL_BATCH_NEON=0
  CPU_INFER=16
else
  export KT_ALL_RESIDENT_ORACLE=0
  export KT_SPLIT_BALANCE_MODE=1
  export KT_SPLIT_INIT_CPU=3
  export KT_SIDE_STREAM=1
  export KT_DECODE_FAST_CB=1
  export KT_OVERLAP_SHARED_EXPERTS="${OVERLAP_SHARED}"
  export KT_MOE_SMALL_BATCH_NEON=1
  CPU_INFER=96
fi

export KT_SHARED_EXPERTS_STREAM=0
export KT_GGUF_TEMPLATE="${DSV4_GGUF_TEMPLATE}"

echo "[BAL LAUNCH] TAG=${TAG} ORACLE=${ORACLE_MODE} OVERLAP_SHARED=${OVERLAP_SHARED} CPU_INFER=${CPU_INFER} K=32 W8A8 TP=1 PORT=${PORT}"

exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size 1 --expert-parallel-size 1 \
  --pp-size 1 --data-parallel-size 1 \
  --moe-a2a-backend none --page-size 128 --quantization compressed-tensors \
  --disable-shared-experts-fusion --dtype bfloat16 --trust-remote-code \
  --disable-radix-cache --mem-fraction-static "${MEM_FRAC}" \
  --context-length 8192 --max-prefill-tokens 8191 --chunked-prefill-size 8192 \
  --swa-full-tokens-ratio 0.5 --max-total-tokens 32768 \
  --random-seed 20261111 --watchdog-timeout 1800 \
  --kt-method LLAMAFILE --kt-num-gpu-experts 32 \
  --kt-weight-path "${DSV4_GGUF_TEMPLATE}" \
  --kt-threadpool-count 4 --kt-cpuinfer "${CPU_INFER}" \
  --max-running-requests 4 --cuda-graph-bs-decode 1 \
  --enable-metrics --stream-interval 1 --decode-log-interval 10 \
  --host 127.0.0.1 --port "${PORT}"

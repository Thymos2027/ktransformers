#!/usr/bin/env bash
set -Eeo pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/experiment/sglang
export DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p "${DSV4_LOG_DIR}" /experiment/prof_out

TAG="${TAG:-oracle_tp1_w8a8}"
PORT="${PORT:-18087}"
TP_SIZE="${TP_SIZE:-1}"
RESIDENT_MODE="${RESIDENT_MODE:-off}"       # off (W8A8) | w4a8
K_EXP="${K_EXP:-32}"
MEM_FRAC="${MEM_FRAC:-0.85}"
CTX="${CTX:-16384}"
GRAPH_BS="${GRAPH_BS:-1 4 8}"
ENABLE_OPS123="${ENABLE_OPS123:-0}"
ENABLE_CUT4A="${ENABLE_CUT4A:-0}"
W4A8_CACHE_DIR="${W4A8_CACHE_DIR:-/opt/w4a8_cache_tp2}"

export KT_ALL_RESIDENT_ORACLE=1
export KT_NPU_GRAPH_PROF=1
export KT_RESIDENT_4BIT_MODE="${RESIDENT_MODE}"
export KT_W4A8_GROUP_SIZE=0
export KT_W4A8_QUANT_MODE=ssz
export KT_W4A8_QMAX=7
export KT_W4A8_QUANT_CHUNK=32
export KT_W4A8_CACHE_DIR="${W4A8_CACHE_DIR}"
export KT_W4A8_SAVE_CACHE=0

export TASK_QUEUE_ENABLE=1
export HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=180
export SGLANG_SET_CPU_AFFINITY=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/opt/pypkg:/experiment/sglang/python:/opt/w4a8_src:/opt/cut4:${PYTHONPATH:-}"
ulimit -n 65536

if [ "${TP_SIZE}" = "2" ]; then
  export ASCEND_RT_VISIBLE_DEVICES=0,1
  export KT_NPU_EXPERIMENTAL_TP2=1
  export KT_ROPE_AIV_SO=/opt/cut2/libfused_qnorm_rope_aiv_tp2.so
else
  export ASCEND_RT_VISIBLE_DEVICES=0
  unset KT_NPU_EXPERIMENTAL_TP2
  export KT_ROPE_AIV_SO=/opt/cut2/libfused_qnorm_rope_aiv.so
fi

# Pure-NPU Oracle: disable all CPU-offload overlap / streaming prefill / mask-route hacks
export KT_SIDE_STREAM=0
export KT_SHARED_EXPERTS_STREAM=0
export KT_OVERLAP_SHARED_EXPERTS=0
export KT_SKIP_R1_ZERO_ADD=0
export KT_PREFILL_STREAM=0
export KT_PREFILL_OPT=0
export KT_PREFILL_SKIP_RESIDENT=0
export KT_PREFILL_W4A8_SPLIT=0
export KT_DYNAMIC_RESIDENT=0
export KT_DYNAMIC_RESIDENT_GUARD=0
export KT_DECODE_RESIDENCY=0
export KT_DECODE_FAST_CB=0
export KT_DSV4_FAST_GRAPH_META=1

export KT_HCPRE_AIV_SO=/opt/cut1/libhc_pre_aiv.so
export KT_W8A8_GEMV_SO=/opt/cut3/libw8a8_nz_gemv_cube.so
export KT_BF16_CUBE_SO=/opt/cut4/libbf16_qkv_cube.so
export KT_MASK_ROUTE_SO=/opt/cut4/libfused_mask_route_aiv.so
export KT_PARTIAL_ROPE_64H_AIV=0
export KT_FUSED_MASK_ROUTE_AIV=0

if [ "${ENABLE_OPS123}" = "1" ]; then
  export KT_HCPRE_AIV=1
  export KT_ROPE_STEP_CACHE=1
  export KT_FUSED_QNORM_ROPE_AIV=1
  export KT_W8A8_NZ_GEMV=1
  export KT_W8A8_NZ_GEMV_MODE=3stage
  export KT_W8A8_NZ_GEMV_MAX_M=12
else
  export KT_HCPRE_AIV=0
  export KT_ROPE_STEP_CACHE=0
  export KT_FUSED_QNORM_ROPE_AIV=0
  export KT_W8A8_NZ_GEMV=0
fi

if [ "${ENABLE_CUT4A}" = "1" ]; then
  export KT_BF16_QKV_CUBE=1
  export KT_BF16_QKV_CUBE_MAX_M=12
else
  export KT_BF16_QKV_CUBE=0
fi

EXTRA_ARGS=()
if [ "${RESIDENT_MODE}" = "w4a8" ]; then
  EXTRA_ARGS+=(--kt-expert-placement-strategy frequency --kt-activation-freq-path /opt/w4a8_src/dsv4_routing_freq.pt)
fi

echo "[ORACLE LAUNCH] TAG=${TAG} TP=${TP_SIZE} MODE=${RESIDENT_MODE} K=${K_EXP} OPS123=${ENABLE_OPS123} CUT4A=${ENABLE_CUT4A} MF=${MEM_FRAC} PORT=${PORT}"

exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size "${TP_SIZE}" --expert-parallel-size 1 \
  --pp-size 1 --data-parallel-size 1 \
  --moe-a2a-backend none --page-size 128 --quantization compressed-tensors \
  --disable-shared-experts-fusion --dtype bfloat16 --trust-remote-code \
  --disable-radix-cache --mem-fraction-static "${MEM_FRAC}" \
  --context-length "${CTX}" --max-prefill-tokens 16384 --chunked-prefill-size 8192 \
  --swa-full-tokens-ratio 0.2 \
  --random-seed 20261111 --watchdog-timeout 1800 \
  --kt-method LLAMAFILE --kt-num-gpu-experts "${K_EXP}" \
  --kt-weight-path "${DSV4_GGUF_TEMPLATE}" \
  --kt-threadpool-count 4 --kt-cpuinfer 16 \
  --max-running-requests 8 --cuda-graph-bs-decode ${GRAPH_BS} \
  --enable-metrics --stream-interval 1 --decode-log-interval 10 \
  --dist-init-addr 127.0.0.1:29509 --host 127.0.0.1 --port "${PORT}" \
  "${EXTRA_ARGS[@]}"

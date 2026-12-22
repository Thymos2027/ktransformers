#!/usr/bin/env bash
set -Eeo pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/experiment/sglang
export DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p "${DSV4_LOG_DIR}" /experiment/w4a8_cache

TAG="${TAG:-w4a8_k160_mtp}"
PORT="${PORT:-18086}"
K_EXP="${K_EXP:-160}"
CTX="${CTX:-32768}"
MEM_FRAC="${MEM_FRAC:-0.88}"
PREFILL_STREAM="${PREFILL_STREAM:-1}"
KT_PLACEMENT="${KT_PLACEMENT:-frequency}"
KT_FREQ_PATH="${KT_FREQ_PATH:-/experiment/dsv4_routing_freq.pt}"
ENABLE_MTP="${ENABLE_MTP:-1}"
ADAPTIVE_CFG="${ADAPTIVE_CFG:-/experiment/scripts/adaptive_b4_s2.json}"
COALESCE_TARGET_BS="${COALESCE_TARGET_BS:-8}"
COALESCE_MS="${COALESCE_MS:-30.0}"
MAX_RUNNING="${MAX_RUNNING:-8}"
GRAPH_BS="${GRAPH_BS:-1 2 4 8}"
SWA_RATIO="${SWA_RATIO:-0.1}"

export KT_RESIDENT_4BIT_MODE="${KT_RESIDENT_4BIT_MODE:-w4a8}"
export KT_W4A8_GROUP_SIZE="${KT_W4A8_GROUP_SIZE:-0}"
export KT_W4A8_QUANT_MODE="${KT_W4A8_QUANT_MODE:-ssz}"
export KT_W4A8_QMAX="${KT_W4A8_QMAX:-7}"
export KT_W4A8_QUANT_CHUNK="${KT_W4A8_QUANT_CHUNK:-32}"
export KT_W4A8_CACHE_DIR="/experiment/w4a8_cache"
export KT_W4A8_SAVE_CACHE="${KT_W4A8_SAVE_CACHE:-1}"

export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=180
export SGLANG_SET_CPU_AFFINITY=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/opt/pypkg:/experiment/sglang/python:/experiment:/experiment/cut4:${PYTHONPATH:-}"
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
export SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND=1

ENABLE_OPS123="${ENABLE_OPS123:-0}"
export KT_HCPRE_AIV_SO=/opt/cut1/libhc_pre_aiv.so
export KT_ROPE_AIV_SO=/opt/cut2/libfused_qnorm_rope_aiv_tp2.so
export KT_W8A8_GEMV_SO=/opt/cut3/libw8a8_nz_gemv_cube.so
export KT_PARTIAL_ROPE_64H_AIV=0
if [ "${ENABLE_OPS123}" = "1" ]; then
  export KT_HCPRE_AIV=1
  export KT_ROPE_STEP_CACHE=1
  export KT_FUSED_QNORM_ROPE_AIV=1
  export KT_W8A8_NZ_GEMV=1
  export KT_W8A8_NZ_GEMV_MODE="${KT_W8A8_NZ_GEMV_MODE:-3stage}"
  export KT_W8A8_NZ_GEMV_MAX_M="${KT_W8A8_NZ_GEMV_MAX_M:-12}"
else
  export KT_HCPRE_AIV=0
  export KT_ROPE_STEP_CACHE=0
  export KT_FUSED_QNORM_ROPE_AIV=0
  export KT_W8A8_NZ_GEMV=0
fi

ENABLE_CUT4="${ENABLE_CUT4:-0}"
export KT_BF16_CUBE_SO=/experiment/cut4/libbf16_qkv_cube.so
export KT_MASK_ROUTE_SO=/experiment/cut4/libfused_mask_route_aiv.so
if [ "${ENABLE_CUT4}" = "1" ]; then
  export KT_BF16_QKV_CUBE="${KT_BF16_QKV_CUBE:-1}"
  export KT_BF16_QKV_CUBE_MAX_M="${KT_BF16_QKV_CUBE_MAX_M:-12}"
  export KT_FUSED_MASK_ROUTE_AIV="${KT_FUSED_MASK_ROUTE_AIV:-1}"
else
  export KT_BF16_QKV_CUBE=0
  export KT_FUSED_MASK_ROUTE_AIV=0
fi

if [ "${PREFILL_STREAM}" = "1" ]; then
  export KT_PREFILL_STREAM=1
  export KT_PREFILL_OPT=1
  export KT_PREFILL_SKIP_RESIDENT="${KT_PREFILL_SKIP_RESIDENT:-0}"
  export KT_PREFILL_W4A8_SPLIT="${KT_PREFILL_W4A8_SPLIT:-0}"
  export KT_DYNAMIC_RESIDENT=0
  export KT_DYNAMIC_RESIDENT_GUARD=0
  export KT_PREFILL_RING_DEPTH="${KT_PREFILL_RING_DEPTH:-4}"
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
  export KT_PREFILL_OPT_CHUNK="${KT_PREFILL_OPT_CHUNK:-8}"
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
if [ "${ENABLE_MTP}" = "1" ]; then
  EXTRA_ARGS+=(--speculative-algorithm EAGLE --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3)
  if [ -n "${ADAPTIVE_CFG}" ] && [ -f "${ADAPTIVE_CFG}" ]; then
    EXTRA_ARGS+=(--speculative-adaptive --speculative-adaptive-config "${ADAPTIVE_CFG}")
  fi
fi

echo "[W4A8-SPEED LAUNCH] TAG=${TAG} MODE=${KT_RESIDENT_4BIT_MODE} K=${K_EXP} G=${KT_W4A8_GROUP_SIZE} QMODE=${KT_W4A8_QUANT_MODE} SAVE_CACHE=${KT_W4A8_SAVE_CACHE} MTP=${ENABLE_MTP} SPLIT_PF=${KT_PREFILL_W4A8_SPLIT:-0} COALESCE=${COALESCE_TARGET_BS}@${COALESCE_MS}ms MF=${MEM_FRAC} PORT=${PORT}"

exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size 2 --expert-parallel-size 1 \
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
  --dist-init-addr 127.0.0.1:29506 --host 127.0.0.1 --port "${PORT}" \
  "${EXTRA_ARGS[@]}"

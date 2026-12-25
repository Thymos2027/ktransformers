#!/usr/bin/env bash
set -Eeo pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/experiment/sglang
export DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p "${DSV4_LOG_DIR}" /experiment/prof_out

ulimit -n 65536
export ASCEND_RT_VISIBLE_DEVICES=0
unset KT_NPU_EXPERIMENTAL_TP2 KT_NPU_EXPERIMENTAL_EP2 KT_SKIP_R1_ZERO_ADD
if [ "$TP" = 2 ]; then
  export ASCEND_RT_VISIBLE_DEVICES=0,1 KT_NPU_EXPERIMENTAL_TP2=1 KT_SKIP_R1_ZERO_ADD=1
  export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=300
fi
export SGLANG_SET_CPU_AFFINITY=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export PYTHONPATH="/opt/pypkg:/experiment/sglang/python:/opt/w4a8_src:/opt/cut4:${PYTHONPATH:-}"
ulimit -n 65536

export KT_NPU_GRAPH_PROF=1
export KT_RESIDENT_4BIT_MODE=w4a8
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

if [ "$TAG" = gmm ]; then exec python3 -u scripts/micro.py; fi
export KT_ALL_RESIDENT_ORACLE=0 KT_SPLIT_BALANCE_MODE="$FORCED" KT_SPLIT_INIT_CPU=3
MAX_TOTAL=32768
if [[ "$TAG" == batch_* ]]; then
  # One c128 page per independent request, plus one spare page.
  MAX_TOTAL=147456
  export KT_SPLIT_INIT_CPU=-1
fi
export KT_SIDE_STREAM=1 KT_DECODE_FAST_CB=1 KT_OVERLAP_SHARED_EXPERTS=1
export KT_MOE_SMALL_BATCH_NEON=1 KT_SHARED_EXPERTS_STREAM=0 KT_GGUF_TEMPLATE="$DSV4_GGUF_TEMPLATE"
export KT_W4A8_GROUP_SIZE=0 KT_W4A8_QUANT_MODE=ssz KT_W4A8_QMAX=7 KT_W4A8_QUANT_CHUNK=32
if [ "$TP" = 1 ]; then export KT_W4A8_QUANT_CHUNK=16; fi
export KT_W4A8_CACHE_DIR="" KT_W4A8_SAVE_CACHE=0
case "$TP-$K" in
  1-72) export KT_W4A8_CACHE_DIR=/opt/w4a8_src/w4a8_cache_tp1 ;;
  2-160) export KT_W4A8_CACHE_DIR=/opt/w4a8_src/w4a8_cache ;;
  1-80) export KT_W4A8_CACHE_DIR=/experiment/cache KT_W4A8_SAVE_CACHE=1 ;;
esac
echo "W4A8 $TAG tp=$TP k=$K forced=$FORCED"
exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size "$TP" --expert-parallel-size 1 \
  --pp-size 1 --data-parallel-size 1 \
  --moe-a2a-backend none --page-size 128 --quantization compressed-tensors \
  --disable-shared-experts-fusion --dtype bfloat16 --trust-remote-code \
  --disable-radix-cache --mem-fraction-static 0.90 \
  --context-length 8192 --max-prefill-tokens 8191 --chunked-prefill-size 8192 \
  --swa-full-tokens-ratio 0.5 --max-total-tokens "$MAX_TOTAL" \
  --random-seed 20261111 --watchdog-timeout 1800 \
  --kt-method LLAMAFILE --kt-num-gpu-experts "$K" --kt-expert-placement-strategy frequency --kt-activation-freq-path /opt/w4a8_src/dsv4_routing_freq.pt \
  --kt-weight-path "${DSV4_GGUF_TEMPLATE}" \
  --kt-threadpool-count 4 --kt-cpuinfer 96 \
  --max-running-requests 8 --cuda-graph-bs-decode 1 2 4 8 \
  --enable-metrics --stream-interval 1 --decode-log-interval 10 \
  --dist-init-addr 127.0.0.1:29509 --host 127.0.0.1 --port "${PORT}"

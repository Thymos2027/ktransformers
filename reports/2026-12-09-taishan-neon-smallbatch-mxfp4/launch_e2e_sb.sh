#!/usr/bin/env bash
set -Eeo pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/experiment/sglang DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p /experiment/logs

phase="${1:?Missing phase (mtp2_base | mtp2_opt | mtp3_opt)}"
export KT_OVERLAP_SHARED_EXPERTS=1
case "$phase" in
  mtp2_base)
    export KT_MOE_SMALL_BATCH_NEON=0
    SPEC_STEPS=2
    SPEC_DRAFT=3
    ;;
  mtp2_opt)
    export KT_MOE_SMALL_BATCH_NEON=1
    SPEC_STEPS=2
    SPEC_DRAFT=3
    ;;
  mtp3_opt)
    export KT_MOE_SMALL_BATCH_NEON=1
    SPEC_STEPS=3
    SPEC_DRAFT=4
    ;;
  *)
    echo "Unsupported phase: $phase" >&2
    exit 2
    ;;
esac

export ASCEND_RT_VISIBLE_DEVICES=0,1
export KT_NPU_EXPERIMENTAL_TP2=1
export KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"

export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120
export SGLANG_SET_CPU_AFFINITY=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True TASK_QUEUE_ENABLE=1
export KT_PREFILL_STREAM=1 KT_DYNAMIC_RESIDENT=1 KT_SIDE_STREAM=1
export KT_SHARED_EXPERTS_STREAM=0 KT_MXFP4_DEPOOL=1 KT_MXFP4_GGUF_DEDUP=1
export KT_PREFILL_STREAM_THRESHOLD=512 KT_STREAM_WARMUP=0 KT_HOT_TAIL_TOKENS=0
export KT_PREFILL_STREAM_CKPT="${DSV4_MODEL_PATH}" KT_MXFP4_CKPT="${DSV4_NATIVE_CKPT}"
export KT_MXFP4_OP_DIR="${KTRANSFORMERS_REPO}/kt-kernel/tools/ascendc_mxfp4"
export KT_MXFP4_SO_DIR=/experiment/mxfp4-kernel KT_GGUF_TEMPLATE="${DSV4_GGUF_TEMPLATE}"
export KT_MXFP4_PREFETCH=1 KT_MXFP4_COPY_THREADS=32 KT_MXFP4_BLK_KERNEL=1
export KT_DECODE_RESIDENCY=0
export KT_PREFILL_OPT=1 KT_DECODE_FAST_CB=1
export KT_PREFILL_OPT_CHUNK=16 KT_PREFILL_OPT_BLOCKDIM=40
export KT_PREFILL_OPT_COPY_THREADS=20 KT_PREFILL_OPT_USE_NT=1
export KT_SKIP_R1_ZERO_ADD=1
export PYTHONPATH="/opt/pypkg:/experiment:${PYTHONPATH:-}"
unset KT_NPU_EXPERIMENTAL_EP2 KT_NPU_EXPERIMENTAL_ATTN_TP1
unset KT_MOE_PHASE_TIMING KT_MOE_PHASE_TIMING_INTERVAL KT_DECODE_TIMING KT_TP2_PREFILL_PROFILE KT_MTP_TIMING

ulimit -n 65536

python3 - <<'PY'
import hashlib, os
import sglang, kt_kernel
from kt_kernel import kt_kernel_ext

assert sglang.__file__.startswith('/experiment/sglang/'), sglang.__file__
ext_real = os.path.realpath(kt_kernel_ext.__file__)
ext_sha = hashlib.sha256(open(ext_real, 'rb').read()).hexdigest()
print(f'[E2E-SB ENV OK] ext_real={ext_real} ext_sha={ext_sha} overlap={os.environ["KT_OVERLAP_SHARED_EXPERTS"]} sb_neon={os.environ["KT_MOE_SMALL_BATCH_NEON"]}', flush=True)
PY

echo "[E2E-SB CONFIG] phase=${phase} tp=2 K=64 c96 mtp_steps=${SPEC_STEPS} draft=${SPEC_DRAFT} sb_neon=${KT_MOE_SMALL_BATCH_NEON}"

exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size 2 --expert-parallel-size 1 --data-parallel-size 1 \
  --moe-a2a-backend none --page-size 128 --quantization compressed-tensors \
  --disable-shared-experts-fusion --dtype bfloat16 --trust-remote-code \
  --disable-radix-cache --mem-fraction-static 0.84 \
  --context-length 32768 --max-prefill-tokens 16384 --chunked-prefill-size 8192 \
  --swa-full-tokens-ratio 0.5 --max-total-tokens 73728 \
  --random-seed 20261111 --watchdog-timeout 1800 \
  --kt-method LLAMAFILE --kt-num-gpu-experts 64 \
  --kt-weight-path "${DSV4_GGUF_TEMPLATE}" --kt-threadpool-count 4 --kt-cpuinfer 96 \
  --max-running-requests 4 --cuda-graph-bs-decode 1 2 4 \
  --speculative-algorithm EAGLE --speculative-num-steps "${SPEC_STEPS}" \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens "${SPEC_DRAFT}" \
  --enable-metrics --stream-interval 1 --decode-log-interval 10 \
  --host 127.0.0.1 --port 18082

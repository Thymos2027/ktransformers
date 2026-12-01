#!/usr/bin/env bash
set -Eeo pipefail
source /workspace/dsv4.env

mode="${1:?Missing mode (off | mtp1 | mtp2 | mtp3)}"

export SGLANG_REPO=/experiment/sglang_3a
export KT_MXFP4_SO_DIR=/experiment/mxfp4-kernel-tp2
export DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p /experiment/logs

export ASCEND_RT_VISIBLE_DEVICES=0,1
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120
export SGLANG_SET_CPU_AFFINITY=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True TASK_QUEUE_ENABLE=1
export PYTHONPATH="/opt/pypkg:/experiment:${PYTHONPATH:-}"
ulimit -n 65536

export KT_NPU_EXPERIMENTAL_TP2=1
export KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"
export KT_PREFILL_STREAM=1 KT_DYNAMIC_RESIDENT=1 KT_SIDE_STREAM=1
export KT_SHARED_EXPERTS_STREAM=0 KT_MXFP4_DEPOOL=1 KT_MXFP4_GGUF_DEDUP=1
export KT_PREFILL_STREAM_THRESHOLD=512 KT_STREAM_WARMUP=0 KT_HOT_TAIL_TOKENS=0
export KT_PREFILL_STREAM_CKPT="${DSV4_MODEL_PATH}" KT_MXFP4_CKPT="${DSV4_NATIVE_CKPT}"
export KT_MXFP4_OP_DIR="${KTRANSFORMERS_REPO}/kt-kernel/tools/ascendc_mxfp4"
export KT_GGUF_TEMPLATE="${DSV4_GGUF_TEMPLATE}"
export KT_MXFP4_PREFETCH=1 KT_MXFP4_COPY_THREADS=32 KT_MXFP4_BLK_KERNEL=1
export KT_DECODE_RESIDENCY=0
export KT_PREFILL_OPT=1 KT_DECODE_FAST_CB=1
export KT_PREFILL_OPT_CHUNK=16 KT_PREFILL_OPT_BLOCKDIM=40
export KT_PREFILL_OPT_COPY_THREADS=20 KT_PREFILL_OPT_USE_NT=1
export KT_SKIP_R1_ZERO_ADD=1
unset KT_NPU_EXPERIMENTAL_EP2 KT_MOE_PHASE_TIMING KT_TP2_PREFILL_PROFILE KT_MTP_TIMING KT_TP2_DECODE_PROFILE

python3 - <<'PY'
import hashlib, os
import sglang, kt_kernel
from kt_kernel import kt_kernel_ext
assert sglang.__file__.startswith('/experiment/sglang_3a/'), sglang.__file__
ext_real = os.path.realpath(kt_kernel_ext.__file__)
ext_sha = hashlib.sha256(open(ext_real, 'rb').read()).hexdigest()
expected = '84b10855408aad089914b97dd115d05358c261c848771212077cb84464079662'
assert ext_sha == expected, f'kt_kernel_ext sha mismatch: {ext_sha}'
print(f'[3A-FORMAL ENV OK] mode={os.environ.get("MODE_TAG","")} ext_sha={ext_sha}', flush=True)
PY

SPEC_ARGS=()
case "$mode" in
  off)
    SPEC_ARGS=()
    ;;
  mtp1)
    SPEC_ARGS=(--speculative-algorithm EAGLE --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2)
    ;;
  mtp2)
    SPEC_ARGS=(--speculative-algorithm EAGLE --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3)
    ;;
  mtp3)
    SPEC_ARGS=(--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4)
    ;;
  *)
    echo "Unsupported mode: $mode" >&2
    exit 2
    ;;
esac

echo "[3A-FORMAL CONFIG] mode=${mode} tp=2 ep=1 dp=1 K=64 kt-cpuinfer=96 skip_r1_zero=1 mf=0.84 max_total=73728 max_req=4 bs=1,2,4 spec=(${SPEC_ARGS[*]:-none})"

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
  "${SPEC_ARGS[@]}" \
  --enable-metrics --stream-interval 1 --decode-log-interval 10 \
  --host 127.0.0.1 --port 18082

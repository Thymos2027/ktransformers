#!/usr/bin/env bash
set -Eeo pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/experiment/sglang DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p /experiment/logs

phase="${1:-tp2k64}"
cpuinfer="${KT_TP2_CPUINFER:-80}"
copy_threads="${KT_TP2_COPY_THREADS:-20}"
chunk="${KT_TP2_CHUNK:-16}"

case "$phase" in
  tp2k64)
    experts=64
    mem_frac="${KT_TP2_MEM_FRAC:-0.84}"
    ;;
  tp2k76)
    experts=76
    mem_frac="${KT_TP2_MEM_FRAC:-0.87}"
    ;;
  tp2k80)
    experts=80
    mem_frac="${KT_TP2_MEM_FRAC:-0.88}"
    ;;
  tp2k64_c88)
    experts=64
    cpuinfer=88
    mem_frac="${KT_TP2_MEM_FRAC:-0.84}"
    ;;
  *)
    echo "Unknown Step 1 phase: $phase" >&2
    exit 2
    ;;
esac

export ASCEND_RT_VISIBLE_DEVICES=0,1
export KT_NPU_EXPERIMENTAL_TP2=1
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
export KT_PREFILL_OPT_CHUNK="${chunk}" KT_PREFILL_OPT_BLOCKDIM=40
export KT_PREFILL_OPT_COPY_THREADS="${copy_threads}" KT_PREFILL_OPT_USE_NT=1
export KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"
export PYTHONPATH="/opt/pypkg:/experiment:${PYTHONPATH:-}"
export STEP1_PHASE="$phase" STEP1_EXPERTS="$experts" STEP1_CPUINFER="$cpuinfer" STEP1_MEM_FRAC="$mem_frac"
unset KT_NPU_EXPERIMENTAL_EP2 KT_NPU_EXPERIMENTAL_ATTN_TP1
unset KT_MOE_PHASE_TIMING KT_MOE_PHASE_TIMING_INTERVAL KT_DECODE_TIMING

ulimit -n 65536

python3 - <<'PY'
import hashlib, json, os
from pathlib import Path
import sglang, kt_kernel
from kt_kernel import kt_kernel_ext

assert sglang.__file__.startswith('/experiment/sglang/'), sglang.__file__
ext_real = os.path.realpath(kt_kernel_ext.__file__)
ext_sha = hashlib.sha256(open(ext_real, 'rb').read()).hexdigest()
expected_ext = '84b10855408aad089914b97dd115d05358c261c848771212077cb84464079662'
assert ext_sha == expected_ext, f'kt_kernel_ext sha mismatch: {ext_sha} != {expected_ext}'
assert hasattr(kt_kernel_ext, 'launch_ascend_cpu_mask_publish')

so_dir = Path(os.environ['KT_MXFP4_SO_DIR'])
for name in ('libmxfp4fast.so', 'libkthostcopy.so'):
    p = so_dir / name
    assert p.is_file(), f'Missing prebuilt kernel: {p}'

keys = (
    'STEP1_PHASE', 'STEP1_EXPERTS', 'STEP1_CPUINFER', 'STEP1_MEM_FRAC',
    'KT_NPU_EXPERIMENTAL_TP2', 'KT_PREFILL_STREAM', 'KT_DYNAMIC_RESIDENT', 'KT_SIDE_STREAM',
    'KT_MXFP4_DEPOOL', 'KT_MXFP4_GGUF_DEDUP', 'KT_PREFILL_OPT', 'KT_PREFILL_OPT_CHUNK',
    'KT_PREFILL_OPT_COPY_THREADS', 'KT_PREFILL_OPT_NUMA_PAIRS', 'KT_DECODE_FAST_CB', 'TASK_QUEUE_ENABLE',
)
cfg = {k: os.environ.get(k) for k in keys}
cfg['kt_ext_real'] = ext_real
cfg['kt_ext_sha256'] = ext_sha
cfg['sglang_file'] = sglang.__file__
print('[TP2 FULLSTACK CONFIG] ' + json.dumps(cfg, sort_keys=True), flush=True)
PY

exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size 2 --expert-parallel-size 1 --data-parallel-size 1 \
  --moe-a2a-backend none --page-size 128 --quantization compressed-tensors \
  --disable-shared-experts-fusion --dtype bfloat16 --trust-remote-code \
  --disable-radix-cache --mem-fraction-static "${mem_frac}" \
  --context-length 8192 --max-prefill-tokens 8191 --chunked-prefill-size 8192 \
  --swa-full-tokens-ratio 0.5 --max-total-tokens 16384 \
  --random-seed 20261111 --watchdog-timeout 600 \
  --kt-method LLAMAFILE --kt-num-gpu-experts "${experts}" \
  --kt-weight-path "${DSV4_GGUF_TEMPLATE}" --kt-threadpool-count 4 --kt-cpuinfer "${cpuinfer}" \
  --max-running-requests 1 --enable-metrics --stream-interval 1 --decode-log-interval 20 \
  --host 127.0.0.1 --port 18082

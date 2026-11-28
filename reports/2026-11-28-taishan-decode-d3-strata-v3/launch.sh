#!/usr/bin/env bash
set -Eeo pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/experiment/sglang DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
phase="${1:-}"
export ASCEND_RT_VISIBLE_DEVICES=0 SGLANG_SET_CPU_AFFINITY=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True TASK_QUEUE_ENABLE=1
export KT_PREFILL_STREAM=1 KT_DYNAMIC_RESIDENT=1 KT_SIDE_STREAM=1
export KT_SHARED_EXPERTS_STREAM=0 KT_MXFP4_DEPOOL=1 KT_MXFP4_GGUF_DEDUP=1
export KT_PREFILL_STREAM_THRESHOLD=512 KT_STREAM_WARMUP=0 KT_HOT_TAIL_TOKENS=0
export KT_PREFILL_STREAM_CKPT="${DSV4_MODEL_PATH}" KT_MXFP4_CKPT="${DSV4_NATIVE_CKPT}"
export KT_MXFP4_OP_DIR="${KTRANSFORMERS_REPO}/kt-kernel/tools/ascendc_mxfp4"
export KT_MXFP4_SO_DIR=/experiment/mxfp4-kernel KT_GGUF_TEMPLATE="${DSV4_GGUF_TEMPLATE}"
export KT_MXFP4_PREFETCH=1 KT_MXFP4_COPY_THREADS=32 KT_MXFP4_BLK_KERNEL=1
export KT_DECODE_RESIDENCY=0
export KT_PREFILL_OPT=1 KT_PREFILL_OPT_CHUNK=8 KT_PREFILL_OPT_BLOCKDIM=40
export KT_PREFILL_OPT_COPY_THREADS=24 KT_PREFILL_OPT_USE_NT=1 KT_PREFILL_OPT_NUMA_PAIR=2,3
export KT_DECODE_FAST_CB=1
export KT_STRATA_RESIDENCY=1
export KT_STRATA_INTERVAL="${KT_STRATA_INTERVAL:-16}"
export KT_STRATA_BUDGET="${KT_STRATA_BUDGET:-24}"
export KT_STRATA_MAX_PER_LAYER="${KT_STRATA_MAX_PER_LAYER:-3}"
export KT_STRATA_RUNNER_UP="${KT_STRATA_RUNNER_UP:-0}"
export KT_STRATA_CACHE_EXPERTS="${KT_STRATA_CACHE_EXPERTS:-768}"
export KT_STRATA_DECAY="${KT_STRATA_DECAY:-0.93}"
export KT_STRATA_HORIZON="${KT_STRATA_HORIZON:-200.0}"
export KT_STRATA_MISS_US="${KT_STRATA_MISS_US:-70.0}"
export KT_STRATA_COST_CACHED_US="${KT_STRATA_COST_CACHED_US:-300.0}"
export KT_STRATA_COST_COLD_US="${KT_STRATA_COST_COLD_US:-800.0}"
export KT_STRATA_MARGIN="${KT_STRATA_MARGIN:-1.5}"
export KT_STRATA_HYSTERESIS="${KT_STRATA_HYSTERESIS:-1.5}"
export KT_STRATA_MIN_SCORE="${KT_STRATA_MIN_SCORE:-4.0}"
export KT_STRATA_MIN_DWELL="${KT_STRATA_MIN_DWELL:-5}"
export KT_STRATA_COOLDOWN="${KT_STRATA_COOLDOWN:-5}"
export KT_STRATA_ALLOW_COLD="${KT_STRATA_ALLOW_COLD:-1}"
export KT_STRATA_ASYNC_BLOCKDIM="${KT_STRATA_ASYNC_BLOCKDIM:-16}"
export KT_STRATA_CACHE_COLD_D2H="${KT_STRATA_CACHE_COLD_D2H:-1}"
export KT_STRATA_CACHE_NUMA="${KT_STRATA_CACHE_NUMA:-1}"
unset KT_NPU_EXPERIMENTAL_TP2 KT_NPU_EXPERIMENTAL_EP2 KT_NPU_EXPERIMENTAL_ATTN_TP1
unset KT_MOE_PHASE_TIMING KT_MOE_PHASE_TIMING_INTERVAL KT_DECODE_TIMING

case "$phase" in
  environment)
    export KT_STRATA_OBSERVE_ONLY=0
    export PYTHONPATH="/experiment:${PYTHONPATH}"
    ;;
  base0|base1)
    export KT_STRATA_OBSERVE_ONLY=1
    export PYTHONPATH="/experiment/pypkg_opt:/experiment:${PYTHONPATH}"
    ;;
  opt0|opt1)
    export KT_STRATA_OBSERVE_ONLY=0
    export PYTHONPATH="/experiment/pypkg_opt:/experiment:${PYTHONPATH}"
    ;;
  *)
    echo "Unknown Direction 3 Strata v3 A/B phase: $phase" >&2
    exit 2
    ;;
esac

export STRATA_PHASE="$phase"
ulimit -n 65536

if [ "$phase" = environment ]; then
  python3 /experiment/environment_probe.py
  python3 /experiment/kernel_probe.py

  echo "=== Building isolated Direction 3 kt-kernel (D1+D2+Native Route Counters+Mask Publish) ==="
  rm -rf /experiment/kt-kernel-opt /experiment/third_party /experiment/pypkg_opt
  cp -a /workspace/sources/ktransformers/kt-kernel /experiment/kt-kernel-opt
  rm -rf /experiment/kt-kernel-opt/build
  mkdir -p /experiment/third_party
  for item in /workspace/sources/ktransformers/third_party/*; do
    base="$(basename "$item")"
    if [ "$base" = "llamafile" ]; then
      cp -a "$item" /experiment/third_party/llamafile
    else
      ln -sfn "$item" "/experiment/third_party/$base"
    fi
  done
  cp /experiment/kt_patch_cpuinfer.h               /experiment/kt-kernel-opt/cpu_backend/cpuinfer.h
  cp /experiment/kt_patch_worker_pool.h            /experiment/kt-kernel-opt/cpu_backend/worker_pool.h
  cp /experiment/kt_patch_worker_pool.cpp          /experiment/kt-kernel-opt/cpu_backend/worker_pool.cpp
  cp /experiment/kt_patch_moe_tp.hpp               /experiment/kt-kernel-opt/operators/moe-tp.hpp
  cp /experiment/kt_patch_moe.hpp                  /experiment/kt-kernel-opt/operators/llamafile/moe.hpp
  cp /experiment/kt_patch_ext_bindings.cpp         /experiment/kt-kernel-opt/ext_bindings.cpp
  cp /experiment/kt_patch_experts_base.py          /experiment/kt-kernel-opt/python/experts_base.py
  cp /experiment/kt_patch_tinyblas_cpu_sgemm.inc   /experiment/third_party/llamafile/tinyblas_cpu_sgemm.inc

  export CPUINFER_ARM_SVE=OFF CPUINFER_ARM_BF16=OFF CPUINFER_ARM_I8MM=OFF
  export CPUINFER_USE_ASCEND_NPU=1
  export ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
  export CPUINFER_PARALLEL=32
  (cd /experiment/kt-kernel-opt && python3 setup.py build_ext --inplace)
  mkdir -p /experiment/pypkg_opt
  ln -sfn /experiment/kt-kernel-opt/python /experiment/pypkg_opt/kt_kernel

  echo "=== Running Direction 3 Strata v3 Zero-Stall Hardware Gate ==="
  PYTHONPATH="/experiment/pypkg_opt:/experiment:${PYTHONPATH}" python3 /experiment/hardware_gate.py
  exit 0
fi

python3 - <<'PY'
import hashlib, json, os, sglang, kt_kernel
from kt_kernel import kt_kernel_ext
assert sglang.__file__.startswith('/experiment/sglang/'), sglang.__file__
ext_real = os.path.realpath(kt_kernel_ext.__file__)
ext_sha = hashlib.sha256(open(ext_real, 'rb').read()).hexdigest()
assert '/experiment/kt-kernel-opt/' in ext_real, ext_real
assert hasattr(kt_kernel_ext, 'launch_ascend_cpu_mask_publish')
keys = (
    'STRATA_PHASE', 'KT_PREFILL_STREAM', 'KT_DYNAMIC_RESIDENT', 'KT_SIDE_STREAM',
    'KT_MXFP4_DEPOOL', 'KT_MXFP4_GGUF_DEDUP', 'KT_STREAM_WARMUP',
    'KT_PREFILL_OPT', 'KT_DECODE_FAST_CB', 'KT_STRATA_RESIDENCY', 'KT_STRATA_OBSERVE_ONLY',
    'KT_STRATA_INTERVAL', 'KT_STRATA_BUDGET', 'KT_STRATA_RUNNER_UP', 'KT_STRATA_CACHE_EXPERTS',
    'KT_STRATA_CACHE_NUMA', 'KT_STRATA_ALLOW_COLD', 'KT_STRATA_ASYNC_BLOCKDIM', 'TASK_QUEUE_ENABLE'
)
cfg = {k: os.environ.get(k) for k in keys}
cfg['kt_ext_real'] = ext_real
cfg['kt_ext_sha256'] = ext_sha
print('[STRATA CONFIG] ' + json.dumps(cfg, sort_keys=True), flush=True)
PY

exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size 1 --expert-parallel-size 1 --data-parallel-size 1 \
  --moe-a2a-backend none --page-size 128 --quantization compressed-tensors \
  --disable-shared-experts-fusion --dtype bfloat16 --trust-remote-code \
  --disable-radix-cache --mem-fraction-static 0.81 \
  --context-length 8192 --max-prefill-tokens 8191 --chunked-prefill-size 8192 \
  --swa-full-tokens-ratio 0.5 --max-total-tokens 16384 \
  --random-seed 20261111 --watchdog-timeout 600 \
  --kt-method LLAMAFILE --kt-num-gpu-experts 32 \
  --kt-weight-path "${DSV4_GGUF_TEMPLATE}" --kt-threadpool-count 4 --kt-cpuinfer 96 \
  --max-running-requests 1 --enable-metrics --stream-interval 1 --decode-log-interval 20 \
  --host 127.0.0.1 --port 18082

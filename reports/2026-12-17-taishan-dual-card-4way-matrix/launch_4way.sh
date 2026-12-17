#!/usr/bin/env bash
set -Eeo pipefail
source /workspace/dsv4.env
mode="${1:?Missing mode (pp2 | tp2 | ep2 | dp2_r0 | dp2_r1)}"
export SGLANG_REPO=/experiment/sglang
export DSV4_LOG_DIR="/experiment/logs/${mode}"
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p "${DSV4_LOG_DIR}"

# Build Prefill v5 indexed host copy library once (~0.5s) if not already built
if [ ! -f /experiment/mxfp4-kernel/libkthostcopy.so.4waybuilt ]; then
  g++ -O3 -std=c++17 -shared -fPIC -pthread \
    /experiment/kt_host_copy_v5.cpp \
    -o /experiment/mxfp4-kernel/libkthostcopy.so.tmp
  mv -f /experiment/mxfp4-kernel/libkthostcopy.so.tmp /experiment/mxfp4-kernel/libkthostcopy.so
  touch /experiment/mxfp4-kernel/libkthostcopy.so.4waybuilt
  echo "[4WAY BUILD] Built /experiment/mxfp4-kernel/libkthostcopy.so"
fi

export HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=180
export SGLANG_SET_CPU_AFFINITY=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True TASK_QUEUE_ENABLE=1
export PYTHONPATH="/opt/pypkg:/experiment:${PYTHONPATH:-}"
ulimit -n 65536

# Unified Full-Stack + Prefill v5 (Skip-Resident + Ring4 + Dec-09 NEON/Overlap/FastMeta)
export KT_PREFILL_SKIP_RESIDENT=1
export KT_PREFILL_RING_DEPTH=4
export KT_PREFILL_STREAM=1 KT_DYNAMIC_RESIDENT=1 KT_DYNAMIC_RESIDENT_GUARD=1 KT_SIDE_STREAM=1
export KT_SHARED_EXPERTS_STREAM=0 KT_MXFP4_DEPOOL=1 KT_MXFP4_GGUF_DEDUP=1
export KT_PREFILL_STREAM_THRESHOLD=640 KT_STREAM_WARMUP=0 KT_HOT_TAIL_TOKENS=0
export KT_PREFILL_STREAM_CKPT="${DSV4_MODEL_PATH}" KT_MXFP4_CKPT="${DSV4_NATIVE_CKPT}"
export KT_MXFP4_OP_DIR="${KTRANSFORMERS_REPO}/kt-kernel/tools/ascendc_mxfp4"
export KT_MXFP4_SO_DIR=/experiment/mxfp4-kernel KT_GGUF_TEMPLATE="${DSV4_GGUF_TEMPLATE}"
export KT_MXFP4_PREFETCH=1 KT_MXFP4_BLK_KERNEL=1
export KT_DECODE_RESIDENCY=0
export KT_PREFILL_OPT=1 KT_DECODE_FAST_CB=1
export KT_PREFILL_OPT_BLOCKDIM=40 KT_PREFILL_OPT_COPY_THREADS=20 KT_PREFILL_OPT_USE_NT=1
export KT_SKIP_R1_ZERO_ADD=1
export KT_TP2_PREFILL_PROFILE=0
export KT_OVERLAP_SHARED_EXPERTS=1
export KT_MOE_SMALL_BATCH_NEON=1
export KT_DSV4_FAST_GRAPH_META=1

unset KT_NPU_EXPERIMENTAL_TP2 KT_NPU_EXPERIMENTAL_EP2 KT_NPU_EXPERIMENTAL_PP2 KT_NPU_EXPERIMENTAL_ATTN_TP1
unset KT_NUMA_NODES KT_PREFILL_OPT_NUMA_PAIR
unset KT_MOE_PHASE_TIMING KT_MOE_PHASE_TIMING_INTERVAL KT_DECODE_TIMING KT_MTP_TIMING

export KT_COALESCE_CFG_PATH="/experiment/coalesce_cfg_${mode}.json"
if [ ! -f "${KT_COALESCE_CFG_PATH}" ]; then
  printf '{"coalesce_ms": 30.0, "target_bs": 1}\n' > "${KT_COALESCE_CFG_PATH}"
fi

extra_flags=()
case "$mode" in
  pp2)
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export KT_NPU_EXPERIMENTAL_PP2=1
    export KT_PP_NUMA_MAP="0,1;2,3"
    export KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"
    export KT_MXFP4_COPY_THREADS=20
    export KT_PREFILL_OPT_CHUNK=8
    tp_size=1; ep_size=1; pp_size=2
    gpu_experts=64; tp_cnt=4; cpuinfer=96
    mem_frac=0.82
    port=18082; dist_addr="127.0.0.1:29500"
    extra_flags+=(--disable-overlap-schedule)
    ;;
  tp2)
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export KT_NPU_EXPERIMENTAL_TP2=1
    export KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"
    export KT_MXFP4_COPY_THREADS=32
    export KT_PREFILL_OPT_CHUNK=16
    tp_size=2; ep_size=1; pp_size=1
    gpu_experts=64; tp_cnt=4; cpuinfer=96
    mem_frac=0.84
    port=18082; dist_addr="127.0.0.1:29500"
    ;;
  ep2)
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export KT_NPU_EXPERIMENTAL_EP2=1
    export KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"
    export KT_MXFP4_COPY_THREADS=32
    export KT_PREFILL_OPT_CHUNK=8
    tp_size=2; ep_size=2; pp_size=1
    gpu_experts=64; tp_cnt=4; cpuinfer=96
    mem_frac=0.84
    port=18082; dist_addr="127.0.0.1:29500"
    ;;
  dp2_r0)
    export ASCEND_RT_VISIBLE_DEVICES=0
    export KT_NUMA_NODES="0,1"
    export KT_PREFILL_OPT_NUMA_PAIR="0,1"
    export KT_MXFP4_COPY_THREADS=20
    export KT_PREFILL_OPT_CHUNK=8
    tp_size=1; ep_size=1; pp_size=1
    gpu_experts=28; tp_cnt=2; cpuinfer=48
    mem_frac=0.81
    port=18082; dist_addr="127.0.0.1:29500"
    ;;
  dp2_r1)
    export ASCEND_RT_VISIBLE_DEVICES=1
    export KT_NUMA_NODES="2,3"
    export KT_PREFILL_OPT_NUMA_PAIR="2,3"
    export KT_MXFP4_COPY_THREADS=20
    export KT_PREFILL_OPT_CHUNK=8
    tp_size=1; ep_size=1; pp_size=1
    gpu_experts=28; tp_cnt=2; cpuinfer=48
    mem_frac=0.81
    port=18083; dist_addr="127.0.0.1:29501"
    ;;
  *)
    echo "Unsupported 4way mode: $mode" >&2
    exit 2
    ;;
esac

python3 - <<'PY'
import hashlib, os
from pathlib import Path
import sglang
from kt_kernel import kt_kernel_ext

assert sglang.__file__.startswith('/experiment/sglang/'), sglang.__file__
ext_real = os.path.realpath(kt_kernel_ext.__file__)
ext_sha = hashlib.sha256(open(ext_real, 'rb').read()).hexdigest()
so_dir = Path(os.environ['KT_MXFP4_SO_DIR'])
for name in ('libmxfp4fast.so', 'libkthostcopy.so'):
    assert (so_dir / name).is_file(), f'Missing prebuilt kernel: {so_dir / name}'
print(f'[4WAY ENV OK] sglang={sglang.__file__} kt_ext_sha={ext_sha}', flush=True)
PY

echo "[4WAY CONFIG] mode=${mode} port=${port} tp=${tp_size} ep=${ep_size} pp=${pp_size} K=${gpu_experts} cpuinfer=${cpuinfer} mf=${mem_frac} skip_res=${KT_PREFILL_SKIP_RESIDENT} ring=${KT_PREFILL_RING_DEPTH}"

exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size "${tp_size}" --expert-parallel-size "${ep_size}" \
  --pp-size "${pp_size}" --data-parallel-size 1 \
  --moe-a2a-backend none --page-size 128 --quantization compressed-tensors \
  --disable-shared-experts-fusion --dtype bfloat16 --trust-remote-code \
  --disable-radix-cache --mem-fraction-static "${mem_frac}" \
  --context-length 32768 --max-prefill-tokens 16384 --chunked-prefill-size 8192 \
  --swa-full-tokens-ratio 0.5 --max-total-tokens 147456 \
  --random-seed 20261111 --watchdog-timeout 1800 \
  --kt-method LLAMAFILE --kt-num-gpu-experts "${gpu_experts}" \
  --kt-weight-path "${DSV4_GGUF_TEMPLATE}" \
  --kt-threadpool-count "${tp_cnt}" --kt-cpuinfer "${cpuinfer}" \
  --max-running-requests 8 --cuda-graph-bs-decode 1 2 4 8 \
  "${extra_flags[@]}" \
  --enable-metrics --stream-interval 1 --decode-log-interval 10 \
  --dist-init-addr "${dist_addr}" --host 127.0.0.1 --port "${port}"

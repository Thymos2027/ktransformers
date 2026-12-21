#!/usr/bin/env bash
set -Eeo pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/experiment/sglang
export DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p "${DSV4_LOG_DIR}"

export HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=180
export SGLANG_SET_CPU_AFFINITY=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True TASK_QUEUE_ENABLE=1
export PYTHONPATH="/opt/pypkg:/experiment:${PYTHONPATH:-}"
ulimit -n 65536

# Exact validated TP2 / K64 / c96 Decode Full-Stack (MTP OFF).
# Short prompts (<500 tok) use hybrid prefill directly; disable streaming prefill
# to avoid unnecessary host pinned-buffer allocs and keep static resident experts.
export ASCEND_RT_VISIBLE_DEVICES=0,1
export KT_NPU_EXPERIMENTAL_TP2=1
export KT_PREFILL_STREAM=0 KT_DYNAMIC_RESIDENT=0 KT_DYNAMIC_RESIDENT_GUARD=0 KT_SIDE_STREAM=1
export KT_PREFILL_OPT=0 KT_PREFILL_SKIP_RESIDENT=0
export KT_SHARED_EXPERTS_STREAM=0 KT_MXFP4_DEPOOL=1 KT_MXFP4_GGUF_DEDUP=1
export KT_PREFILL_STREAM_CKPT="${DSV4_MODEL_PATH}" KT_MXFP4_CKPT="${DSV4_NATIVE_CKPT}"
export KT_MXFP4_OP_DIR="${KTRANSFORMERS_REPO}/kt-kernel/tools/ascendc_mxfp4"
export KT_MXFP4_SO_DIR=/experiment/mxfp4-kernel KT_GGUF_TEMPLATE="${DSV4_GGUF_TEMPLATE}"
export KT_DECODE_RESIDENCY=0
export KT_DECODE_FAST_CB=1
export KT_SKIP_R1_ZERO_ADD=1
export KT_TP2_PREFILL_PROFILE=0
export KT_OVERLAP_SHARED_EXPERTS=1
export KT_MOE_SMALL_BATCH_NEON=1
export KT_DSV4_FAST_GRAPH_META=1

unset KT_NPU_EXPERIMENTAL_EP2 KT_NPU_EXPERIMENTAL_PP2 KT_NPU_EXPERIMENTAL_ATTN_TP1
unset KT_NUMA_NODES KT_PREFILL_OPT_NUMA_PAIR
unset KT_MOE_PHASE_TIMING KT_MOE_PHASE_TIMING_INTERVAL KT_DECODE_TIMING KT_MTP_TIMING

export KT_COALESCE_CFG_PATH="/experiment/coalesce_cfg_tp2.json"
printf '{"coalesce_ms": 30.0, "target_bs": 1}\n' > "${KT_COALESCE_CFG_PATH}"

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
print(f'[THINK-EVAL ENV OK] sglang={sglang.__file__} kt_ext_sha={ext_sha}', flush=True)
PY

echo "[THINK-EVAL CONFIG] TP2 K=64 cpuinfer=96 mf=0.84 ctx=49152 swa_ratio=0.1 max_total=auto max_req=16 MTP=OFF"

exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size 2 --expert-parallel-size 1 \
  --pp-size 1 --data-parallel-size 1 \
  --moe-a2a-backend none --page-size 128 --quantization compressed-tensors \
  --disable-shared-experts-fusion --dtype bfloat16 --trust-remote-code \
  --disable-radix-cache --mem-fraction-static 0.84 \
  --context-length 49152 --max-prefill-tokens 16384 --chunked-prefill-size 8192 \
  --swa-full-tokens-ratio 0.1 \
  --random-seed 20261111 --watchdog-timeout 3600 \
  --kt-method LLAMAFILE --kt-num-gpu-experts 64 \
  --kt-weight-path "${DSV4_GGUF_TEMPLATE}" \
  --kt-threadpool-count 4 --kt-cpuinfer 96 \
  --max-running-requests 16 --cuda-graph-bs-decode 1 2 4 8 16 \
  --enable-metrics --stream-interval 1 --decode-log-interval 10 \
  --dist-init-addr 127.0.0.1:29500 --host 127.0.0.1 --port 18082

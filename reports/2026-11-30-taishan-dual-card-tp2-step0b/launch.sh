#!/usr/bin/env bash
set -Ee -o pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/reference/sglang DSV4_LOG_DIR=/experiment
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
phase="$1"
export ASCEND_RT_VISIBLE_DEVICES=0,1
if [[ "$phase" == single || "$phase" == build ]]; then
    export ASCEND_RT_VISIBLE_DEVICES=0
fi
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 TASK_QUEUE_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/experiment:${PYTHONPATH:-}"
export KT_PREFILL_OPT_SRC=/experiment/mxfp4_fused_fast.cpp
export KT_PREFILL_OPT_COPY_SRC=/experiment/kt_host_copy.cpp
export KT_MXFP4_SO_DIR=/experiment/mxfp4-kernel
export KT_GGUF_TEMPLATE="${DSV4_GGUF_TEMPLATE}"
export KT_PREFILL_OPT_CHUNK=8 KT_PREFILL_OPT_BLOCKDIM=40
export KT_PREFILL_OPT_COPY_THREADS=24 KT_PREFILL_OPT_USE_NT=1
export OMP_NUM_THREADS=4
exec timeout --signal=TERM --kill-after=12s 210s python3 -u /experiment/step0b_probe.py "$phase"

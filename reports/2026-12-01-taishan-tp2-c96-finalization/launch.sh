#!/usr/bin/env bash
set -Eeo pipefail
source /workspace/dsv4.env
export SGLANG_REPO=/experiment/sglang DSV4_LOG_DIR=/experiment/logs
source "${DSV4_TOOLS}/dsv4_env.sh"
set -u
cd /experiment
mkdir -p /experiment/logs

phase="${1:?Missing phase name}"
case "$phase" in
  c80_a|c80_b)
    tp=2; experts=64; cpuinfer=80; mem_frac=0.84; chunk_opt=16; copy_threads=20
    ctx=32768; max_prefill=16384; chunk_pf=8192; max_total=147456; max_req=8; bs_list="1 2 4 8"
    skip_r1_zero=1
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export KT_NPU_EXPERIMENTAL_TP2=1
    export KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"
    ;;
  c96_a|c96_b)
    tp=2; experts=64; cpuinfer=96; mem_frac=0.84; chunk_opt=16; copy_threads=20
    ctx=32768; max_prefill=16384; chunk_pf=8192; max_total=147456; max_req=8; bs_list="1 2 4 8"
    skip_r1_zero=1
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export KT_NPU_EXPERIMENTAL_TP2=1
    export KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"
    ;;
  tp2_c96_b16)
    tp=2; experts=64; cpuinfer=96; mem_frac=0.84; chunk_opt=16; copy_threads=20
    ctx=32768; max_prefill=32767; chunk_pf=16384; max_total=294912; max_req=16; bs_list="1 2 4 8 16"
    skip_r1_zero=1
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export KT_NPU_EXPERIMENTAL_TP2=1
    export KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"
    ;;
  tp2_c96_32k)
    tp=2; experts=64; cpuinfer=96; mem_frac=0.84; chunk_opt=16; copy_threads=20
    ctx=65536; max_prefill=65535; chunk_pf=32768; max_total=73728; max_req=1; bs_list="1"
    skip_r1_zero=1
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export KT_NPU_EXPERIMENTAL_TP2=1
    export KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"
    ;;
  tp1_k32_c96_qual)
    tp=1; experts=32; cpuinfer=96; mem_frac=0.81; chunk_opt=8; copy_threads=24
    ctx=16384; max_prefill=16383; chunk_pf=8192; max_total=0; max_req=2; bs_list="1 2"
    skip_r1_zero=0
    export ASCEND_RT_VISIBLE_DEVICES=0
    unset KT_NPU_EXPERIMENTAL_TP2
    export KT_PREFILL_OPT_NUMA_PAIR="2,3"
    ;;
  *)
    echo "Unsupported Step 1 phase: $phase" >&2
    exit 2
    ;;
esac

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
export KT_PREFILL_OPT_CHUNK="${chunk_opt}" KT_PREFILL_OPT_BLOCKDIM=40
export KT_PREFILL_OPT_COPY_THREADS="${copy_threads}" KT_PREFILL_OPT_USE_NT=1
export KT_TP2_PREFILL_PROFILE=1
export KT_SKIP_R1_ZERO_ADD="${skip_r1_zero}"
export PYTHONPATH="/opt/pypkg:/experiment:${PYTHONPATH:-}"
unset KT_NPU_EXPERIMENTAL_EP2 KT_NPU_EXPERIMENTAL_ATTN_TP1
unset KT_MOE_PHASE_TIMING KT_MOE_PHASE_TIMING_INTERVAL KT_DECODE_TIMING

ulimit -n 65536

python3 - <<'PY'
import hashlib, os
from pathlib import Path
import sglang, kt_kernel
from kt_kernel import kt_kernel_ext

assert sglang.__file__.startswith('/experiment/sglang/'), sglang.__file__
ext_real = os.path.realpath(kt_kernel_ext.__file__)
ext_sha = hashlib.sha256(open(ext_real, 'rb').read()).hexdigest()
expected_ext = '84b10855408aad089914b97dd115d05358c261c848771212077cb84464079662'
assert ext_sha == expected_ext, f'kt_kernel_ext sha mismatch: {ext_sha} != {expected_ext}'
so_dir = Path(os.environ['KT_MXFP4_SO_DIR'])
for name in ('libmxfp4fast.so', 'libkthostcopy.so'):
    assert (so_dir / name).is_file(), f'Missing prebuilt kernel: {so_dir / name}'
print('[STEP1 ENV OK] ext_sha=' + ext_sha, flush=True)
PY

echo "[STEP1 CONFIG] phase=${phase} tp=${tp} ep=1 dp=1 K=${experts} kt-cpuinfer=${cpuinfer} skip_r1_zero=${skip_r1_zero} mf=${mem_frac} chunk_opt=${chunk_opt} copy_threads=${copy_threads} max_total=${max_total} max_req=${max_req}"

extra_args=()
if [ "${max_total}" -gt 0 ]; then
  extra_args+=(--max-total-tokens "${max_total}")
fi
# shellcheck disable=SC2206
bs_arr=(${bs_list})

exec python3 -m sglang.launch_server \
  --model-path "${DSV4_MODEL_PATH}" --device npu --attention-backend ascend \
  --tensor-parallel-size "${tp}" --expert-parallel-size 1 --data-parallel-size 1 \
  --moe-a2a-backend none --page-size 128 --quantization compressed-tensors \
  --disable-shared-experts-fusion --dtype bfloat16 --trust-remote-code \
  --disable-radix-cache --mem-fraction-static "${mem_frac}" \
  --context-length "${ctx}" --max-prefill-tokens "${max_prefill}" --chunked-prefill-size "${chunk_pf}" \
  --swa-full-tokens-ratio 0.5 "${extra_args[@]}" \
  --random-seed 20261111 --watchdog-timeout 1800 \
  --kt-method LLAMAFILE --kt-num-gpu-experts "${experts}" \
  --kt-weight-path "${DSV4_GGUF_TEMPLATE}" --kt-threadpool-count 4 --kt-cpuinfer "${cpuinfer}" \
  --max-running-requests "${max_req}" --cuda-graph-bs-decode "${bs_arr[@]}" \
  --enable-metrics --stream-interval 1 --decode-log-interval 10 \
  --host 127.0.0.1 --port 18082

#!/usr/bin/env bash
set -Eeo pipefail
WORK=/data/deploy/dsv4-w4a8-speed-20261221

echo "=== [PHASE 1] Patch SGLang with env-gated Cut #4A + #4B at $(date) ==="
python3 "${WORK}/cut4/prepare_cut4_sglang.py" "${WORK}/sglang"

echo "=== [TRACK 2B - Arm 5] W4A8 K=160 + Prefill v6 + MTP2(B<=4) + Ops #1/#2/#3 + Cut #4A/#4B at $(date) ==="
bash "${WORK}/scripts/run_speed_arm.sh" w4a8_k160_mtp_b4_v6_ops1234 \
  K_EXP=160 CTX=32768 MEM_FRAC=0.90 PREFILL_STREAM=1 KT_PREFILL_W4A8_SPLIT=1 \
  ENABLE_MTP=1 ADAPTIVE_CFG=/experiment/scripts/adaptive_b4_s2.json \
  ENABLE_OPS123=1 ENABLE_CUT4=1 KT_W4A8_SAVE_CACHE=0

echo "=== [TRACK 2B - Arm 5B] W4A8 K=160 + Prefill v6 + No-MTP + Ops #1/#2/#3 + Cut #4A/#4B at $(date) ==="
bash "${WORK}/scripts/run_speed_arm.sh" w4a8_k160_nomtp_v6_ops1234 \
  K_EXP=160 CTX=32768 MEM_FRAC=0.88 PREFILL_STREAM=1 KT_PREFILL_W4A8_SPLIT=1 \
  ENABLE_MTP=0 ENABLE_OPS123=1 ENABLE_CUT4=1 KT_W4A8_SAVE_CACHE=0

echo "=== [TRACK 3] Single-Card TP1 W4A8-SSZ (K=72 + K=80, NPU 2 only) at $(date) ==="
bash "${WORK}/scripts/run_tp1_w4a8.sh"

echo "=== [ALL TRACK 2B + TRACK 3 COMPLETE] at $(date) ==="
npu-smi info | grep -E '910B4|No running' || true

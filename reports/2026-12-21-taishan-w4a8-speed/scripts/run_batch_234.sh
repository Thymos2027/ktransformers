#!/usr/bin/env bash
set -uo pipefail
WORK=/data/deploy/dsv4-w4a8-speed-20261221
S="${WORK}/scripts/run_speed_arm.sh"

echo "=== [BATCH 2-3-4] Start at $(date) ==="

echo "--- [ARM 2] w4a8_k160_mtp_b4_v6 ---"
bash "${S}" w4a8_k160_mtp_b4_v6 \
  K_EXP=160 MEM_FRAC=0.90 ENABLE_MTP=1 \
  ADAPTIVE_CFG=/experiment/scripts/adaptive_b4_s2.json \
  KT_PREFILL_W4A8_SPLIT=1 KT_W4A8_SAVE_CACHE=0 \
  COALESCE_TARGET_BS=8 ENABLE_OPS123=0 || echo "[WARN] ARM 2 failed with rc=$?"

echo "--- [ARM 3] w4a8_k160_mtp_b8_v6 ---"
bash "${S}" w4a8_k160_mtp_b8_v6 \
  K_EXP=160 MEM_FRAC=0.90 ENABLE_MTP=1 \
  ADAPTIVE_CFG=/experiment/scripts/adaptive_b8_s2.json \
  KT_PREFILL_W4A8_SPLIT=1 KT_W4A8_SAVE_CACHE=0 \
  COALESCE_TARGET_BS=8 ENABLE_OPS123=0 || echo "[WARN] ARM 3 failed with rc=$?"

echo "--- [ARM 4] w4a8_k160_mtp_b4_v6_ops123 ---"
bash "${S}" w4a8_k160_mtp_b4_v6_ops123 \
  K_EXP=160 MEM_FRAC=0.90 ENABLE_MTP=1 \
  ADAPTIVE_CFG=/experiment/scripts/adaptive_b4_s2.json \
  KT_PREFILL_W4A8_SPLIT=1 KT_W4A8_SAVE_CACHE=0 \
  COALESCE_TARGET_BS=8 ENABLE_OPS123=1 || echo "[WARN] ARM 4 failed with rc=$?"

echo "=== [BATCH 2-3-4] Finished at $(date) ==="
npu-smi info | grep -E '910B4|No running' || true

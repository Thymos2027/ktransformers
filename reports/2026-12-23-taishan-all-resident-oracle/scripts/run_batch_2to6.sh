#!/usr/bin/env bash
set -Eeo pipefail
S=/data/deploy/dsv4-all-resident-oracle-20261223/scripts/run_oracle_arm.sh

echo ">>> [BATCH] Arm 2: oracle_tp1_w4a8"
TP_SIZE=1 CAPTURE_PROF=1 bash "${S}" oracle_tp1_w4a8 \
  RESIDENT_MODE=w4a8 K_EXP=72 W4A8_CACHE_DIR=/opt/w4a8_cache_tp1 MEM_FRAC=0.87 ENABLE_OPS123=0 ENABLE_CUT4A=0

echo ">>> [BATCH] Arm 3: oracle_tp1_w4a8_ops1234a"
TP_SIZE=1 CAPTURE_PROF=0 bash "${S}" oracle_tp1_w4a8_ops1234a \
  RESIDENT_MODE=w4a8 K_EXP=72 W4A8_CACHE_DIR=/opt/w4a8_cache_tp1 MEM_FRAC=0.87 ENABLE_OPS123=1 ENABLE_CUT4A=1

echo ">>> [BATCH] Arm 4: oracle_tp2_w8a8"
TP_SIZE=2 CAPTURE_PROF=1 bash "${S}" oracle_tp2_w8a8 \
  RESIDENT_MODE=off K_EXP=64 MEM_FRAC=0.85 ENABLE_OPS123=0 ENABLE_CUT4A=0

echo ">>> [BATCH] Arm 5: oracle_tp2_w4a8"
TP_SIZE=2 CAPTURE_PROF=1 bash "${S}" oracle_tp2_w4a8 \
  RESIDENT_MODE=w4a8 K_EXP=160 W4A8_CACHE_DIR=/opt/w4a8_cache_tp2 MEM_FRAC=0.87 ENABLE_OPS123=0 ENABLE_CUT4A=0

echo ">>> [BATCH] Arm 6: oracle_tp2_w4a8_ops1234a"
TP_SIZE=2 CAPTURE_PROF=0 bash "${S}" oracle_tp2_w4a8_ops1234a \
  RESIDENT_MODE=w4a8 K_EXP=160 W4A8_CACHE_DIR=/opt/w4a8_cache_tp2 MEM_FRAC=0.87 ENABLE_OPS123=1 ENABLE_CUT4A=1

echo ">>> [BATCH] ALL 5 REMAINING ARMS COMPLETE"

#!/usr/bin/env bash
set -Eeo pipefail
S=/data/deploy/dsv4-cpu-npu-balance-20261223/scripts/run_balance_arm.sh

echo ">>> [BAL BATCH] Container 1/3: bal_ov1 (KT_OVERLAP_SHARED_EXPERTS=1, 7 splits: 6:0..0:6-KT)"
bash "${S}" bal_ov1 0 1 "6,5,4,3,2,1,0"

echo ">>> [BAL BATCH] Container 2/3: bal_ov0 (KT_OVERLAP_SHARED_EXPERTS=0, 7 splits: 6:0..0:6-KT)"
bash "${S}" bal_ov0 0 0 "6,3,2,1,0"

echo ">>> [BAL BATCH] Container 3/3: bal_oracle (Point H: 0:6-Oracle, KT removed, same prompt & stack)"
bash "${S}" bal_oracle 1 0 "0"

echo ">>> [BAL BATCH] ALL 3 CONTAINERS (15 POINTS) COMPLETE"

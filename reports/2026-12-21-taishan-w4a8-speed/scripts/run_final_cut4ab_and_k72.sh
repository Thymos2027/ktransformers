#!/usr/bin/env bash
set -Eeo pipefail
WORK=/data/deploy/dsv4-w4a8-speed-20261221

echo "=== [FINALE 0] Promote Cut #4B v2 (i32/i64 LUT) & run NPU 2 gate at $(date) ==="
cp -f "${WORK}/cut4/libfused_mask_route_aiv_v2.so" "${WORK}/cut4/libfused_mask_route_aiv.so"
sudo -n docker run --rm --name dsv4-w4a8-cut4b-v2-gate --privileged --network host \
  --device=/dev/davinci2 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v "${WORK}:/experiment" \
  -e ASCEND_RT_VISIBLE_DEVICES=0 -e PYTHONPATH=/experiment/cut4 -e KT_FUSED_MASK_ROUTE_AIV=1 \
  --entrypoint /bin/bash dsv4-tp2-trial:20261111-kv-cap -c '
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 - <<PY
import torch, torch_npu, kt_cut4
dev = torch.device("npu:0")
E, k = 256, 6
perm = torch.randperm(E)
mask = torch.zeros(E, dtype=torch.bool); mask[perm[:160]] = True
lut64 = torch.full((E,), -1, dtype=torch.int64)
lut64[torch.nonzero(mask, as_tuple=False).view(-1)] = torch.arange(160, dtype=torch.int64)
mask, lut64 = mask.to(dev), lut64.to(dev)
for id_dt in (torch.int32, torch.int64):
    for w_dt in (torch.bfloat16, torch.float32):
        for bs in (1, 4, 8, 12):
            ids = torch.randint(0, E, (bs, k), dtype=id_dt, device=dev)
            ws = torch.randn((bs, k), dtype=w_dt, device=dev)
            ig = mask[ids]
            ref_i = torch.where(ig, lut64[ids].to(id_dt), torch.zeros_like(ids))
            ref_w = torch.where(ig, ws, torch.zeros_like(ws))
            out = kt_cut4.try_fused_mask_route_aiv(ids, ws, mask, lut64)
            assert out is not None, f"None for {id_dt} {w_dt}"
            torch.npu.synchronize()
            assert torch.equal(ref_i, out[0]) and torch.equal(ref_w, out[1]), f"Mismatch {id_dt} {w_dt} bs={bs}"
print("[GATE Cut4B-v2 i64-LUT] ALL 16 CASES 0-ULP BIT-EXACT PASS!")
PY
'

echo "=== [FINALE 1 - Arm 5-Full] W4A8 K=160 + Prefill v6 + MTP2(B<=4) + Ops #1/#2/#3 + Cut #4A+#4B at $(date) ==="
bash "${WORK}/scripts/run_speed_arm.sh" w4a8_k160_mtp_b4_v6_ops1234ab \
  K_EXP=160 CTX=32768 MEM_FRAC=0.90 PREFILL_STREAM=1 KT_PREFILL_W4A8_SPLIT=1 \
  ENABLE_MTP=1 ADAPTIVE_CFG=/experiment/scripts/adaptive_b4_s2.json \
  ENABLE_OPS123=1 ENABLE_CUT4=1 KT_W4A8_SAVE_CACHE=0

echo "=== [FINALE 2 - Arm 5B-Full] W4A8 K=160 + Prefill v6 + No-MTP + Ops #1/#2/#3 + Cut #4A+#4B at $(date) ==="
bash "${WORK}/scripts/run_speed_arm.sh" w4a8_k160_nomtp_v6_ops1234ab \
  K_EXP=160 CTX=32768 MEM_FRAC=0.88 PREFILL_STREAM=1 KT_PREFILL_W4A8_SPLIT=1 \
  ENABLE_MTP=0 ENABLE_OPS123=1 ENABLE_CUT4=1 KT_W4A8_SAVE_CACHE=0

echo "=== [FINALE 3 - TP1 K=72 Cache-Hit + 30.5K Proof] at $(date) ==="
CNAME="dsv4-w4a8-tp1_w4a8_k72_32k"
PORT=18087
sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true
sudo -n docker run -d --name "${CNAME}" --privileged --network host --shm-size 64g \
  --device=/dev/davinci2 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /data/llm:/models:ro \
  -v /data/deploy/dsv4-20261104:/workspace:ro \
  -v /data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python:/opt/pypkg/kt_kernel:ro \
  -v "${WORK}:/experiment" \
  -e TAG="tp1_w4a8_k72_32k" -e PORT="${PORT}" -e K_EXP=72 -e CTX=32768 -e MEM_FRAC=0.88 \
  -e SWA_RATIO=0.1 -e PREFILL_STREAM=0 -e KT_PREFILL_W4A8_SPLIT=0 -e KT_W4A8_SAVE_CACHE=0 \
  -e MAX_RUNNING=8 -e GRAPH_BS="1 2 4 8" -e COALESCE_TARGET_BS=8 \
  --entrypoint /bin/bash dsv4-tp2-trial:20261111-kv-cap /experiment/scripts/launch_tp1_w4a8.sh >/dev/null
t0=$(date +%s)
for i in $(seq 1 300); do
  curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && break
  sleep 5
done
echo "[tp1_w4a8_k72_32k cache-hit] startup=$(($(date +%s) - t0))s"
python3 -u "${WORK}/scripts/bench_tp1_w4a8.py" \
  --url "http://127.0.0.1:${PORT}" --arm "tp1_w4a8_k72_32k" \
  --out-json "${WORK}/logs/tp1_w4a8_k72_32k.json" 2>&1 | tee "${WORK}/logs/tp1_w4a8_k72_32k_v2_bench.log"
sudo -n docker logs "${CNAME}" > "${WORK}/logs/tp1_w4a8_k72_32k_v2_server.log" 2>&1 || true
sudo -n docker stop --timeout 60 "${CNAME}" >/dev/null 2>&1 || true
sudo -n docker rm -f "${CNAME}" >/dev/null 2>&1 || true

echo "=== [ALL FINALE RUNS COMPLETE] at $(date) ==="
npu-smi info | grep -E '910B4|No running' || true

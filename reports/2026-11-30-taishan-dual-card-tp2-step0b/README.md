# TaiShan 双卡 TP2 Step 0b：`I=1024` 切片与数值门禁

本轮承接 Step 0（[2026-11-29-taishan-dual-card-prefill](../2026-11-29-taishan-dual-card-prefill/README.md)），在物理 NPU 2/5 上独立验证 TP2（`E=256, H=4096, I_local=1024`）流式 Prefill v4 的底层核扩展、strided STNP staging、数值精度门禁以及核隔离下的耗时表现：

1. **AscendC 核扩展 (`mxfp4_fused_fast.cpp`)**：新增 `IN=1024` 特化路径（`S_HALF=512, S_NB=32, S_BLK_BYTES=544=17×32B`，精确 32B 对齐），同时保证 `IN=2048/4096` 与原 v3 逐字节零回归。
2. **Host Copy 扩展 (`kt_host_copy.cpp`)**：新增 `kt_copy_pool_copy_layer_tp`，`gate/up` 按专家内半行切片、`down` 按 `544 B/行` 做全 16B 对齐 `STNP` 非临时存储拷贝，且全线程末尾仅发一次 `dmb ishst`。
3. **验证门禁 (`step0b_probe.py`)**：
   - `I=2048` 单卡转换与 Step 0 的 `w13/s13/w2/s2` SHA-256 逐字节零回归；
   - TP2 两卡 `w13/s13` 与单卡切片 100% 逐字节一致；
   - TP2 两卡 `w2/s2`（`IN=1024`）反量化与原始 GGUF MXFP4 核验（`min_cosine >= 0.9995`）；
   - `M=64, top_k=6` 批量输入下 `tp2_gmm`（`all_reduce` 后两卡逐字节一致）相对 `single_gmm` 及精确 `FP32` 参照的数值门禁（`cosine >= 0.999`）；
   - 同步采集 `COPY_THREADS=24`（与 Step 0 横比）与 `COPY_THREADS=20`（Step 1 核隔离定标）的 `stage_ms` / `convert_ms` / `total_ms`。
